"""
Streaming corpus construction for OWL2Vec_Standalone.py.   FraudGraphUK, 2 Sep 2026.

WHY. The upstream standalone materialises every walk in RAM three times over (the walker's
set, `walk_sentences`, then `all_doc`), so the corpus size bounds the graph the tool can
handle at all. On the FraudGraphUK graph (11.45 GB resident) the frozen configuration (walk
depth 6, cap 100, all 458,015 roots) produces ~45.8M walks, ~16 GB in RAM, on a 15.8 GB
machine. This module writes walks to disk as they are generated and gensim trains from the
file (`Word2Vec(corpus_file=...)`, LineSentence format: one sentence per line, tokens
separated by spaces). Corpus RAM drops to near zero; only the graph stays resident.

SEMANTICS, and why no decision was needed. The upstream `RandomWalker.extract` accumulates
canonical walks into ONE set across all roots. A canonical walk begins with its root's name,
so walks from different roots can never collide; the global set therefore de-duplicates only
WITHIN a root, and `extract_root` (per-root set) reproduces it exactly. Duplicates are neither
kept nor lost relative to the reference implementation.

SHUFFLE. The upstream calls `random.shuffle(all_doc)` on the whole corpus. A file cannot be
shuffled in place, so `build_corpus` assigns each sentence to one of N buckets uniformly at
random, then shuffles each bucket in memory and concatenates. That is equivalent to sorting
by an i.i.d. random key (bucket id + a uniform tie-breaker), which yields a uniformly random
permutation -- the same distribution as an in-memory shuffle, at a memory cost of one bucket.

CHECKPOINTS. The walk phase is the ~7.7-day part. Every `checkpoint_every` roots the file is
flushed and fsynced and a progress record is written atomically (temp file + os.replace)
carrying the numpy RNG state, so a restart truncates the file to the recorded offset,
restores the RNG, and continues. A finished walk file is recognised and not regenerated, so
a failure in the training phase does not cost the walk phase again -- and does not even
require the graph to be loaded.

REPRODUCIBILITY. The walker prunes with `np.random.choice` over `list(walks)`, where `walks`
is a set of vertex tuples hashed by name (rdf2vec/graph.py). Set iteration order therefore
depends on Python's string-hash randomisation, so two processes only draw the same subsample
when PYTHONHASHSEED is fixed. The standalone refuses to run a capped configuration without it.
"""
import base64
import hashlib
import json
import os
import pickle
import random
import re
import time

import numpy as np

_WS = re.compile(r'\s')


def safe_token(tok):
    """A token must not contain whitespace in LineSentence format; IRIs never should."""
    return _WS.sub('%20', tok)


def read_lines(path):
    """Yield non-empty lines of a UTF-8 text file without their newline."""
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if line:
                yield line


def _atomic_write_bytes(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fmt_duration(seconds):
    seconds = max(0.0, float(seconds))
    if seconds < 3600:
        return '%.1f min' % (seconds / 60)
    if seconds < 86400:
        return '%.2f h' % (seconds / 3600)
    return '%.2f d' % (seconds / 86400)


def _rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float('nan')


class WalkStreamer(object):
    """Generate canonical walks root by root and append them to `walks_uri.txt` in cache_dir."""

    def __init__(self, cache_dir, roots, depth, cap, seed,
                 checkpoint_every=500, log_every=100, log=print):
        roots = sorted(set(str(r) for r in roots))
        # A seeded shuffle spreads the node types (people cost 2.15 s/root, addresses 0.18 s) so
        # the observed rate is stationary and the ETA is meaningful. It changes nothing about the
        # corpus as a multiset: the corpus is shuffled again before training.
        random.Random(seed).shuffle(roots)
        self.roots = roots
        self.depth, self.cap, self.seed = depth, cap, seed
        self.checkpoint_every = max(1, int(checkpoint_every))
        self.log_every = max(1, int(log_every))
        self.log = log
        self.walks_path = os.path.join(cache_dir, 'walks_uri.txt')
        self.progress_path = self.walks_path + '.progress.json'
        self.fingerprint = self._fingerprint()
        self._abort_after = int(os.environ.get('OWL2VEC_TEST_ABORT_AFTER_ROOTS', '0'))

    def _fingerprint(self):
        h = hashlib.sha1()
        h.update(('depth=%s|cap=%s|seed=%s|n=%d\n' % (self.depth, self.cap, self.seed,
                                                      len(self.roots))).encode('utf-8'))
        for r in self.roots:
            h.update(r.encode('utf-8'))
            h.update(b'\n')
        return h.hexdigest()

    def _load_progress(self):
        if not (os.path.exists(self.progress_path) and os.path.exists(self.walks_path)):
            return None
        try:
            with open(self.progress_path, 'r', encoding='utf-8') as f:
                p = json.load(f)
        except (OSError, ValueError):
            return None
        if p.get('fingerprint') != self.fingerprint:
            return None
        if os.path.getsize(self.walks_path) < p['byte_offset']:
            return None
        return p

    def is_complete(self):
        p = self._load_progress()
        return bool(p) and p['roots_done'] == len(self.roots)

    def result(self):
        p = self._load_progress()
        return self.walks_path, p['n_walks']

    def _checkpoint(self, f, roots_done, n_walks, elapsed):
        f.flush()
        os.fsync(f.fileno())
        record = {
            'fingerprint': self.fingerprint,
            'roots_done': roots_done,
            'roots_total': len(self.roots),
            'n_walks': n_walks,
            'byte_offset': f.tell(),
            'elapsed_s': elapsed,
            'depth': self.depth, 'cap': str(self.cap), 'seed': self.seed,
            'np_rng_state': base64.b64encode(pickle.dumps(np.random.get_state())).decode('ascii'),
            'written_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        _atomic_write_bytes(self.progress_path, json.dumps(record).encode('utf-8'))

    def run(self, graph, walker):
        total = len(self.roots)
        p = self._load_progress()
        if p:
            roots_done, n_walks, elapsed0 = p['roots_done'], p['n_walks'], p['elapsed_s']
            with open(self.walks_path, 'r+b') as f:
                f.truncate(p['byte_offset'])
            np.random.set_state(pickle.loads(base64.b64decode(p['np_rng_state'])))
            self.log('Resuming walks at root %s of %s (%s walks so far, %s elapsed before restart)'
                     % (format(roots_done, ','), format(total, ','), format(n_walks, ','),
                        _fmt_duration(elapsed0)))
        else:
            for path in (self.walks_path, self.progress_path):
                if os.path.exists(path):
                    os.replace(path, path + '.stale')
            roots_done, n_walks, elapsed0 = 0, 0, 0.0
            np.random.seed(self.seed)
            self.log('Walking %s roots, depth %s, cap %s, seed %s -> %s'
                     % (format(total, ','), self.depth, self.cap, self.seed, self.walks_path))
        if roots_done == total:
            return self.walks_path, n_walks

        t0 = time.time()
        f = open(self.walks_path, 'ab')
        try:
            for i in range(roots_done, total):
                walks = walker.extract_root(graph, self.roots[i])
                if walks:
                    f.write(('\n'.join(' '.join(safe_token(t) for t in w) for w in walks)
                             + '\n').encode('utf-8'))
                    n_walks += len(walks)
                done = i + 1
                if done % self.log_every == 0 or done == total:
                    dt = time.time() - t0
                    rate = (done - roots_done) / dt if dt > 0 else 0.0
                    eta = (total - done) / rate if rate > 0 else float('inf')
                    self.log('  roots %s/%s (%.2f%%)  walks %s  elapsed %s  rate %.2f roots/s  ETA %s  rss %.1f GB'
                             % (format(done, ','), format(total, ','), 100.0 * done / total,
                                format(n_walks, ','), _fmt_duration(elapsed0 + dt), rate,
                                _fmt_duration(eta), _rss_gb()))
                if done % self.checkpoint_every == 0 or done == total:
                    self._checkpoint(f, done, n_walks, elapsed0 + time.time() - t0)
                if self._abort_after and done == self._abort_after:
                    raise RuntimeError('OWL2VEC_TEST_ABORT_AFTER_ROOTS=%d reached (test hook)' % done)
        finally:
            f.close()
        return self.walks_path, n_walks


def build_corpus(out_path, sources, seed, n_buckets=128, log=print):
    """
    Write the shuffled training corpus to out_path in LineSentence format.

    sources: list of (name, iterable of str) -- each string one sentence, tokens space-separated,
    no newline. Empty strings are skipped. Returns (total_lines, {name: count}).
    Uniform random permutation by random bucket assignment + in-bucket shuffle (see module doc).
    """
    rng = random.Random(seed + 1)
    tmp_dir = os.path.dirname(os.path.abspath(out_path))
    paths = [os.path.join(tmp_dir, 'corpus_bucket_%03d.tmp' % b) for b in range(n_buckets)]
    counts = {}
    files = [open(p, 'wb') for p in paths]
    try:
        for name, it in sources:
            n = 0
            for line in it:
                if not line:
                    continue
                files[rng.randrange(n_buckets)].write(line.encode('utf-8') + b'\n')
                n += 1
            counts[name] = n
            log('  %-16s %s sentences' % (name, format(n, ',')))
    finally:
        for fh in files:
            fh.close()

    total = 0
    with open(out_path, 'wb') as out:
        for p in paths:
            with open(p, 'rb') as fh:
                lines = [ln for ln in fh.read().split(b'\n') if ln]
            rng.shuffle(lines)
            if lines:
                out.write(b'\n'.join(lines) + b'\n')
            total += len(lines)
            os.remove(p)
        out.flush()
        os.fsync(out.fileno())
    log('  corpus           %s sentences -> %s' % (format(total, ','), out_path))
    return total, counts
