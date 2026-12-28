import os
import sys
import gc
import time
import argparse
import random
import multiprocessing
import gensim
import configparser
import nltk

# nltk >= 3.9 tokenises with 'punkt_tab'; older releases used 'punkt'. Both are fetched quietly
# so the run does not stall on a download prompt, and the check below turns a missing resource
# into an immediate failure instead of a crash after the 22-minute projection.
# FraudGraphUK, 2 Sep 2026.
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
try:
    nltk.word_tokenize('probe')
except LookupError as e:
    sys.exit('nltk tokenizer data missing and could not be downloaded: %s' % e)

from owl2vec_star.lib.RDF2Vec_Embed import get_rdf2vec_walks, construct_kg_walker
from owl2vec_star.lib.Label import pre_process_words, URI_parse
from owl2vec_star.lib.Onto_Projection import Reasoner, OntologyProjection
from owl2vec_star.lib.Streaming import WalkStreamer, build_corpus, read_lines, safe_token

parser = argparse.ArgumentParser()
parser.add_argument("--ontology_file", type=str, default=None, help="The input ontology for embedding")
parser.add_argument("--embedding_dir", type=str, default=None, help="The output embedding directory")
parser.add_argument("--embedding_file", type=str, default=None, help="The output embedding file")
parser.add_argument("--config_file", type=str, default='default.cfg', help="Configuration file")
parser.add_argument("--URI_Doc", help="Using URI document", action="store_true")
parser.add_argument("--Lit_Doc", help="Using literal document", action="store_true")
parser.add_argument("--Mix_Doc", help="Using mixture document", action="store_true")
# FraudGraphUK additions (2 Sep 2026). The two phases exist so the owlready2 projection (phase 1)
# and the rdf2vec graph (phase 2, 11.45 GB on the full graph) are never resident together.
parser.add_argument("--projection_only", action="store_true",
                    help="Phase 1: compute the projection, entities, axioms and annotations into "
                         "cache_dir, then exit.")
parser.add_argument("--from_cache", action="store_true",
                    help="Phase 2: read projection.ttl / entities.txt / axioms.txt / "
                         "annotations_pre.txt from cache_dir and skip the projection entirely.")
parser.add_argument("--allow_unseeded_hash", action="store_true",
                    help="Run a capped configuration without PYTHONHASHSEED (NOT reproducible).")
FLAGS, unparsed = parser.parse_known_args()

# read and combine configurations
# overwrite the parameters in the configuration file by the command parameters
config = configparser.ConfigParser()
config.read(FLAGS.config_file, encoding='utf-8')
if not config.has_section('BASIC') or not config.has_section('DOCUMENT') or not config.has_section('MODEL'):
    sys.exit('Config %s not found or incomplete (needs [BASIC], [DOCUMENT], [MODEL]).' % FLAGS.config_file)


def cfg(section, key, default=None):
    return config[section][key] if config.has_option(section, key) else default


def log(msg):
    print(msg, flush=True)


# REPRODUCIBILITY. The walker prunes with np.random.choice (rdf2vec/walkers/random.py), and
# numpy is seeded nowhere in this run path -- config 'seed' reaches gensim only, further down.
# With walks_per_graph = inf the prune selects everything, so the walk SET is deterministic and
# the omission is invisible. The moment a finite cap is set, the draw becomes a real random
# subsample and two runs produce different corpora. Seeded here from the same config value that
# already drives gensim, so one number governs the whole run. Added 1 Sep 2026 (FraudGraphUK).
import numpy as _np
_seed = int(cfg('MODEL', 'seed', 42))
_np.random.seed(_seed)
random.seed(_seed)
log('Seeded numpy and random with %d (walk pruning is otherwise unseeded).' % _seed)

# The per-root walk cap (100). 'inf' or absent keeps upstream's exhaustive enumeration.
_cap_raw = str(cfg('DOCUMENT', 'walk_cap', 'inf')).strip().lower()
WALK_CAP = float('inf') if _cap_raw in ('', 'inf', 'none') else int(_cap_raw)
STREAM = str(cfg('DOCUMENT', 'stream_walks', 'yes')).strip().lower() == 'yes'
if WALK_CAP != float('inf') and os.environ.get('PYTHONHASHSEED') is None and not FLAGS.allow_unseeded_hash:
    sys.exit('walk_cap = %d prunes over set iteration order, which follows Python string hashing. '
             'Set PYTHONHASHSEED (the launcher does) or pass --allow_unseeded_hash to run '
             'non-reproducibly.' % WALK_CAP)
log('Walk cap per root: %s | streaming: %s | PYTHONHASHSEED=%s'
    % (WALK_CAP, STREAM, os.environ.get('PYTHONHASHSEED')))

if FLAGS.ontology_file is not None:
    config['BASIC']['ontology_file'] = FLAGS.ontology_file
if FLAGS.embedding_dir is not None:
    config['BASIC']['embedding_dir'] = FLAGS.embedding_dir
if FLAGS.embedding_file is not None:
    config['BASIC']['embedding_file'] = FLAGS.embedding_file
if FLAGS.URI_Doc:
    config['DOCUMENT']['URI_Doc'] = 'yes'
if FLAGS.Lit_Doc:
    config['DOCUMENT']['Lit_Doc'] = 'yes'
if FLAGS.Mix_Doc:
    config['DOCUMENT']['Mix_Doc'] = 'yes'
if 'cache_dir' not in config['DOCUMENT']:
    config['DOCUMENT']['cache_dir'] = './cache'
if not os.path.exists(config['DOCUMENT']['cache_dir']):
    os.makedirs(config['DOCUMENT']['cache_dir'])
if 'embedding_dir' not in config['BASIC']:
    config['BASIC']['embedding_dir'] = os.path.join(config['DOCUMENT']['cache_dir'], 'output')

cache_dir = config['DOCUMENT']['cache_dir']
CACHE_FILES = {
    'projection': os.path.join(cache_dir, 'projection.ttl'),
    'entities': os.path.join(cache_dir, 'entities.txt'),
    'axioms': os.path.join(cache_dir, 'axioms.txt'),
    'annotations_pre': os.path.join(cache_dir, 'annotations_pre.txt'),
}
if FLAGS.from_cache:
    missing = [p for p in CACHE_FILES.values() if not os.path.exists(p)]
    if missing:
        sys.exit('--from_cache: missing %s. Run phase 1 (--projection_only) first.' % missing)
    config['DOCUMENT']['ontology_projection'] = 'no'
    config['DOCUMENT']['pre_entity_file'] = CACHE_FILES['entities']
    config['DOCUMENT']['pre_axiom_file'] = CACHE_FILES['axioms']
    config['DOCUMENT']['pre_annotation_file'] = CACHE_FILES['annotations_pre']
    config['BASIC']['ontology_file'] = CACHE_FILES['projection']
    log('Phase 2: reading the projection and its side files from %s' % cache_dir)

start_time = time.time()
if ('ontology_projection' in config['DOCUMENT'] and config['DOCUMENT']['ontology_projection'] == 'yes') or \
        'pre_entity_file' not in config['DOCUMENT'] or 'pre_axiom_file' not in config['DOCUMENT'] or \
        'pre_annotation_file' not in config['DOCUMENT']:
    log('\n Access the ontology ...')
    projection = OntologyProjection(config['BASIC']['ontology_file'], reasoner=Reasoner.STRUCTURAL, only_taxonomy=False,
                                    bidirectional_taxonomy=True, include_literals=True, avoid_properties=set(),
                                    additional_preferred_labels_annotations=set(),
                                    additional_synonyms_annotations=set(),
                                    memory_reasoner='13351')
else:
    projection = None

# Ontology projection
if 'ontology_projection' in config['DOCUMENT'] and config['DOCUMENT']['ontology_projection'] == 'yes':
    log('\nCalculate the ontology projection ...')
    projection.extractProjection()
    onto_projection_file = CACHE_FILES['projection']
    projection.saveProjectionGraph(onto_projection_file)
    ontology_file = onto_projection_file
else:
    ontology_file = config['BASIC']['ontology_file']

# Extract and save seed entities (classes and individuals)
# Or read entities specified by the user
if 'pre_entity_file' in config['DOCUMENT']:
    entities = [line.strip() for line in open(config['DOCUMENT']['pre_entity_file'], encoding='utf-8') if line.strip()]
else:
    log('\nExtract classes and individuals ...')
    projection.extractEntityURIs()
    classes = projection.getClassURIs()
    individuals = projection.getIndividualURIs()
    entities = classes.union(individuals)
    with open(CACHE_FILES['entities'], 'w', encoding='utf-8') as f:
        for e in sorted(entities):
            f.write('%s\n' % e)

# Extract axioms in Manchester Syntax if it is not pre_axiom_file is not set
if 'pre_axiom_file' not in config['DOCUMENT']:
    log('\nExtract axioms ...')
    projection.createManchesterSyntaxAxioms()
    with open(CACHE_FILES['axioms'], 'w', encoding='utf-8') as f:
        for ax in projection.axioms_manchester:
            f.write('%s\n' % ax)

# If pre_annotation_file is set, directly read annotations
# else, read annotations including rdfs:label and other literals from the ontology
#   Extract annotations: 1) English label of each entity, by rdfs:label or skos:preferredLabel
#                        2) None label annotations as sentences of the literal document
uri_label, annotations = dict(), list()
RDFS_LABEL = 'http://www.w3.org/2000/01/rdf-schema#label'

# First line of an annotations_pre.txt that THIS script wrote. Its preferred labels have already
# been through pre_process_words, and that function is NOT idempotent: nltk tokenises '"' to
# '``' (open) and "''" (close), and a second pass turns the closing quote back into '``'. So a
# --from_cache run used to produce a different token from a single-phase run for any label
# carrying a double quote -- 579 of the register's 5,734,779 company names, 0.0101%, about five
# in the 49,500 sample. Small, but a difference between two runs of the same configuration is
# exactly the kind of thing that costs a day when it is met without an explanation.
# The sentinel is ONE token beginning with '#', so upstream's own reader skips it on len < 2.
# A hand-written pre_annotation_file has no sentinel and is pre-processed as upstream does.
# FraudGraphUK, 7 Sep 2026.
PRE_ANNOTATION_SENTINEL = '#owl2vec-star-pre_annotation-v1-preprocessed'

if 'pre_annotation_file' in config['DOCUMENT']:
    preprocessed = False
    with open(config['DOCUMENT']['pre_annotation_file'], encoding='utf-8') as f:
        for i, line in enumerate(f):
            tmp = line.strip().split()
            if i == 0 and len(tmp) == 1 and tmp[0] == PRE_ANNOTATION_SENTINEL:
                preprocessed = True
                continue
            if len(tmp) < 2:
                continue
            if tmp[1] == RDFS_LABEL:
                uri_label[tmp[0]] = tmp[2:] if preprocessed else pre_process_words(tmp[2:])
            else:
                annotations.append([tmp[0]] + tmp[2:])
    log('Read %s preferred labels and %s annotations from %s (%s).'
        % (format(len(uri_label), ','), format(len(annotations), ','),
           config['DOCUMENT']['pre_annotation_file'],
           'already tokenised' if preprocessed else 'tokenising on read'))

else:
    log('\nExtract annotations ...')
    projection.indexAnnotations()
    for e in entities:
        if e in projection.entityToPreferredLabels and len(projection.entityToPreferredLabels[e]) > 0:
            # sorted() so the chosen label does not depend on set order between runs
            label = sorted(projection.entityToPreferredLabels[e])[0]
            uri_label[e] = pre_process_words(words=label.split())
    for e in entities:
        if e in projection.entityToAllLexicalLabels:
            for v in projection.entityToAllLexicalLabels[e]:
                if (v is not None) and \
                        (not (e in projection.entityToPreferredLabels and v in projection.entityToPreferredLabels[e])):
                    annotation = [e] + v.split()
                    annotations.append(annotation)

    with open(os.path.join(cache_dir, 'annotations.txt'), 'w', encoding='utf-8') as f:
        for e in projection.entityToPreferredLabels:
            for v in projection.entityToPreferredLabels[e]:
                f.write('%s preferred_label %s\n' % (e, v))
        for a in annotations:
            f.write('%s\n' % ' '.join(a))
    # The loadable twin of annotations.txt. Upstream's pre_annotation_file reader expects
    # '<uri> <predicate> <words...>' with rdfs:label as the predicate for the preferred label, a
    # format annotations.txt does not use -- so annotations.txt could never be read back. This
    # file can, and is what --from_cache reads. Labels are re-tokenised exactly as above.
    with open(CACHE_FILES['annotations_pre'], 'w', encoding='utf-8') as f:
        f.write('%s\n' % PRE_ANNOTATION_SENTINEL)
        for e in sorted(uri_label):
            if uri_label[e]:
                f.write('%s %s %s\n' % (e, RDFS_LABEL, ' '.join(uri_label[e])))
        for a in annotations:
            f.write('%s annotation %s\n' % (a[0], ' '.join(a[1:])))

if FLAGS.projection_only:
    log('\nPhase 1 complete in %.1f s: %s' % (time.time() - start_time, ', '.join(sorted(CACHE_FILES.values()))))
    log('Next: run again with --from_cache for the walks and the training.')
    sys.exit(0)


# Some entities have English labels
# Keep the name of built-in properties (those starting with http://www.w3.org)
# Some entities have no labels, then use the words in their URI name
def label_item(item):
    if item in uri_label:
        return uri_label[item]
    elif item.startswith('http://www.w3.org'):
        return [item.split('#')[1].lower()]
    elif item.startswith('http://'):
        return URI_parse(uri=item)
    else:
        return [item.lower()]


def label_sentence(tokens):
    out = []
    for item in tokens:
        out += label_item(item=item)
    return out


use_uri = cfg('DOCUMENT', 'URI_Doc') == 'yes'
use_lit = cfg('DOCUMENT', 'Lit_Doc') == 'yes'
use_mix = cfg('DOCUMENT', 'Mix_Doc') == 'yes'
mix_type = cfg('DOCUMENT', 'Mix_Type', 'random')

axiom_sentences = list()
axiom_file = CACHE_FILES['axioms']
if use_uri and os.path.exists(axiom_file):
    for line in open(axiom_file, encoding='utf-8'):
        axiom_sentence = [item for item in line.strip().split()]
        if axiom_sentence:
            axiom_sentences.append(axiom_sentence)

embedding_dir = config['BASIC']['embedding_dir']
if not os.path.exists(embedding_dir):
    os.makedirs(embedding_dir)
model_path = embedding_dir + config['BASIC']['embedding_file']
# ---------------------------------------------------------------------- training progress
# gensim reports through the `logging` module and is SILENT without it, which is how the first
# build ran: its walk printed a line every 100 roots (Streaming.py) and the training phase that
# follows printed nothing at all. That build stopped at 23% of the walk and never reached training,
# so NOBODY HAS MEASURED how long this phase takes on this corpus -- and hours of silence at the
# tail of a 32-hour job cannot be told apart from a hang. INFO logging gives one line per epoch
# plus roughly one intra-epoch line a second; the callback adds a clean line in this script's own
# format so `status_full.ps1`'s tail stays readable beside gensim's structured lifecycle dicts.
# After epoch 1 there is an ETA for the rest. Added 8 Sep 2026 (FraudGraphUK).
# Nothing here touches the corpus, the model or reproducibility: it is reporting only.
import logging

logging.basicConfig(format='%(asctime)s %(levelname)s %(message)s',
                    level=logging.INFO, stream=sys.stderr)


class EpochLogger(gensim.models.callbacks.CallbackAny2Vec):
    """One line per epoch through log(), with a running mean and an estimate of what is left."""

    def __init__(self, total):
        self.total = total
        self.epoch = 0
        self.t0 = None

    def on_train_begin(self, model):
        self.t0 = time.time()
        log('Training %d epochs on %s workers; a line follows each one.'
            % (self.total, model.workers))

    def on_epoch_end(self, model):
        self.epoch += 1
        elapsed = time.time() - (self.t0 or time.time())
        per = elapsed / max(1, self.epoch)
        left = per * (self.total - self.epoch)
        log('EPOCH %d/%d done in %.1f min total (mean %.1f min/epoch, ~%.1f min left), vocab %s'
            % (self.epoch, self.total, elapsed / 60, per / 60, left / 60,
               format(len(model.wv), ',')))


w2v_kwargs = dict(vector_size=int(config['MODEL']['embed_size']),
                  window=int(config['MODEL']['window']),
                  workers=multiprocessing.cpu_count(),
                  sg=1, epochs=int(config['MODEL']['iteration']),
                  negative=int(config['MODEL']['negative']),
                  min_count=int(config['MODEL']['min_count']), seed=int(config['MODEL']['seed']),
                  callbacks=[EpochLogger(int(config['MODEL']['iteration']))])

# ---------------------------------------------------------------------- which entities are walk roots
# root_types (DOCUMENT) restricts which entities are used as WALK ROOTS. It has been in full.cfg
# and enforced by transfer/launch_full.ps1 since 4 Sep 2026 and was read by nothing until now, so
# every entity was a root -- including persons, which the design excludes and which full.cfg measures at
# 2.15 s per root against 0.39 for an address. The launcher's check therefore gave false
# assurance: it passed while the setting did nothing. FraudGraphUK, 7 Sep 2026.
#
# THE FILTER IS ON ROOTS ONLY, never on `entities`. Walks still REACH a person through
# hasOfficer or hasBeneficialOwner, and `entities` still supplies every preferred label, so the
# literal document is unchanged. Only the starting points move.
#
# TYPE COMES FROM THE LOCAL NAME's prefix, which is how build_abox.py mints an individual:
# http://fraudgraphuk.org/id/<type>_<key>. Schema entities -- the TBox classes and properties,
# whose local names carry no '_' prefix -- are ALWAYS roots: the design excludes person individuals, not
# the ontology, and dropping the class nodes would weaken the ontology-awareness under test.
#
# A NAMED TYPE THAT MATCHES NOTHING IS FATAL, not a silent no-op, because both ways this can go
# wrong are otherwise invisible. The first build mints `org_` while full.cfg says `organisation`,
# so a literal prefix match would have selected zero organisations and said nothing; and a config
# whose type names are all wrong would have walked the schema alone. The alias table below covers
# the known spelling, and the error message prints the prefixes actually present.
ROOT_TYPE_ALIASES = {'organisation': ('org', 'organisation')}


def _local_name(iri):
    for sep in ('#', '/'):
        if sep in iri:
            iri = iri.rsplit(sep, 1)[-1]
    return iri


def _type_token(iri):
    name = _local_name(iri)
    return name.split('_', 1)[0].lower() if '_' in name else None


def select_walk_roots(all_entities, spec):
    wanted = [t.strip().lower() for t in (spec or '').split(',') if t.strip()]
    if not wanted:
        log('root_types is not set: every entity is a walk root (upstream behaviour).')
        return sorted(all_entities)
    prefix_to_type = {}
    for t in wanted:
        for p in ROOT_TYPE_ALIASES.get(t, (t,)):
            prefix_to_type[p] = t
    counts = dict((t, 0) for t in wanted)
    dropped = {}
    schema = 0
    roots = []
    for e in all_entities:
        token = _type_token(e)
        if token is None:
            schema += 1
            roots.append(e)
        elif token in prefix_to_type:
            counts[prefix_to_type[token]] += 1
            roots.append(e)
        else:
            dropped[token] = dropped.get(token, 0) + 1
    log('\nWalk roots, root_types = %s' % spec)
    for t in wanted:
        log('    %-14s %s' % (t, format(counts[t], ',')))
    log('    %-14s %s   (TBox classes and properties, always roots)' % ('schema', format(schema, ',')))
    for token in sorted(dropped):
        log('    dropped %-6s %s' % (token, format(dropped[token], ',')))
    unmatched = [t for t in wanted if counts[t] == 0]
    if unmatched:
        sys.exit('root_types names %s, which matched no entity. Prefixes present: %s. Check the '
                 'names build_abox.py mints against DOCUMENT.root_types (and ROOT_TYPE_ALIASES).'
                 % (', '.join(unmatched), ', '.join(sorted(dropped)) or 'none'))
    if not roots:
        sys.exit('root_types = %s selected no walk roots at all.' % spec)
    log('    %s of %s entities are roots (%.1f%%)\n'
        % (format(len(roots), ','), format(len(all_entities), ','),
           100.0 * len(roots) / max(1, len(all_entities))))
    return sorted(roots)


walk_roots = select_walk_roots(entities, cfg('DOCUMENT', 'root_types', ''))

if STREAM:
    # ------------------------------------------------------------------ streaming path
    # Walks go to disk root by root (checkpointed), the literal and mixture documents are
    # derived from that file in a second pass, the corpus is bucket-shuffled on disk, and
    # gensim trains from the file. See owl2vec_star/lib/Streaming.py.
    walks_path, n_walks = None, 0
    if use_uri or use_lit or use_mix:
        streamer = WalkStreamer(cache_dir=cache_dir, roots=walk_roots,
                                depth=int(config['DOCUMENT']['walk_depth']), cap=WALK_CAP, seed=_seed,
                                checkpoint_every=int(cfg('DOCUMENT', 'checkpoint_every', 500)),
                                log_every=int(cfg('DOCUMENT', 'log_every', 100)), log=log)
        if streamer.is_complete():
            walks_path, n_walks = streamer.result()
            log('\nWalk file already complete (%s walks) -- not regenerated, graph not loaded.'
                % format(n_walks, ','))
        else:
            log('\nGenerate URI document (streamed) ...')
            t_load = time.time()
            kg, walker = construct_kg_walker(onto_file=ontology_file, walker_type=config['DOCUMENT']['walker'],
                                             walk_depth=int(config['DOCUMENT']['walk_depth']),
                                             walks_per_graph=WALK_CAP)
            log('Graph loaded in %.1f s' % (time.time() - t_load))
            walks_path, n_walks = streamer.run(kg, walker)
            del kg, walker
            gc.collect()
        log('Extracted %s walks for %s roots' % (format(n_walks, ','), format(len(walk_roots), ',')))
        log('Extracted %d axiom sentences' % len(axiom_sentences))

    sources = []
    if use_uri:
        sources.append(('walks_uri', read_lines(walks_path)))
        sources.append(('axioms_uri', (' '.join(safe_token(t) for t in s) for s in axiom_sentences)))
    if use_lit:
        log('\nGenerate literal document (streamed) ...')

        def _lit_annotations():
            for annotation in annotations:
                processed_words = pre_process_words(annotation[1:])
                if len(processed_words) > 0:
                    yield ' '.join(safe_token(t) for t in (label_item(item=annotation[0]) + processed_words))

        def _lit_walks():
            for line in read_lines(walks_path):
                yield ' '.join(safe_token(t) for t in label_sentence(line.split(' ')))

        sources.append(('annotations_lit', _lit_annotations()))
        sources.append(('walks_lit', _lit_walks()))
        sources.append(('axioms_lit', (' '.join(safe_token(t) for t in label_sentence(s)) for s in axiom_sentences)))
    if use_mix:
        log('\nGenerate mixture document (streamed) ...')

        def _mix(sentence):
            if mix_type == 'all':
                for index in range(len(sentence)):
                    mix_sentence = list()
                    for i, item in enumerate(sentence):
                        mix_sentence += [item] if i == index else label_item(item=item)
                    yield ' '.join(safe_token(t) for t in mix_sentence)
            elif mix_type == 'random':
                random_index = random.randint(0, len(sentence) - 1)
                mix_sentence = list()
                for i, item in enumerate(sentence):
                    mix_sentence += [item] if i == random_index else label_item(item=item)
                yield ' '.join(safe_token(t) for t in mix_sentence)

        def _mix_all():
            for line in read_lines(walks_path):
                for s in _mix(line.split(' ')):
                    yield s
            for sentence in axiom_sentences:
                for s in _mix(sentence):
                    yield s

        sources.append(('mix', _mix_all()))

    log('\nAssemble and shuffle the corpus on disk ...')
    corpus_path = os.path.join(cache_dir, 'corpus.txt')
    total, counts = build_corpus(corpus_path, sources, seed=_seed,
                                 n_buckets=int(cfg('DOCUMENT', 'shuffle_buckets', 128)), log=log)
    log('URI_Doc: %d, Lit_Doc: %d, Mix_Doc: %d'
        % (counts.get('walks_uri', 0) + counts.get('axioms_uri', 0),
           counts.get('annotations_lit', 0) + counts.get('walks_lit', 0) + counts.get('axioms_lit', 0),
           counts.get('mix', 0)))
    log('Time for document construction: %s seconds' % (time.time() - start_time))

    start_time = time.time()
    if 'pre_train_model' not in config['MODEL'] or not os.path.exists(config['MODEL']['pre_train_model']):
        log('\nTrain the embedding model from %s (%s sentences, %d workers) ...'
            % (corpus_path, format(total, ','), w2v_kwargs['workers']))
        model_ = gensim.models.Word2Vec(corpus_file=corpus_path, **w2v_kwargs)
    else:
        log('\nFine-tune the pre-trained embedding model ...')
        model_ = gensim.models.Word2Vec.load(config['MODEL']['pre_train_model'])
        if total > 0:
            model_.min_count = int(config['MODEL']['min_count'])
            model_.build_vocab(corpus_file=corpus_path, update=True)
            model_.train(corpus_file=corpus_path, total_words=model_.corpus_total_words,
                         epochs=int(config['MODEL']['epoch']))
else:
    # ------------------------------------------------------------------ upstream in-memory path
    # Kept unchanged in behaviour (plus save_document) so the streaming path can be tested
    # against it. Do not use on the full graph: it needs the whole corpus in RAM three times.
    walk_sentences, URI_Doc = list(), list()
    if use_uri:
        log('\nGenerate URI document ...')
        walks_ = get_rdf2vec_walks(onto_file=ontology_file, walker_type=config['DOCUMENT']['walker'],
                                   walk_depth=int(config['DOCUMENT']['walk_depth']), classes=walk_roots,
                                   walks_per_graph=WALK_CAP)
        log('Extracted %d walks for %d roots' % (len(walks_), len(walk_roots)))
        walk_sentences += [list(map(str, x)) for x in walks_]
        log('Extracted %d axiom sentences' % len(axiom_sentences))
        URI_Doc = walk_sentences + axiom_sentences

    Lit_Doc = list()
    if use_lit:
        log('\nGenerate literal document ...')
        for annotation in annotations:
            processed_words = pre_process_words(annotation[1:])
            if len(processed_words) > 0:
                Lit_Doc.append(label_item(item=annotation[0]) + processed_words)
        log('Extracted %d annotation sentences' % len(Lit_Doc))
        for sentence in walk_sentences:
            Lit_Doc.append(label_sentence(sentence))
        for sentence in axiom_sentences:
            Lit_Doc.append(label_sentence(sentence))

    Mix_Doc = list()
    if use_mix:
        log('\nGenerate mixture document ...')
        for sentence in walk_sentences + axiom_sentences:
            if mix_type == 'all':
                for index in range(len(sentence)):
                    mix_sentence = list()
                    for i, item in enumerate(sentence):
                        mix_sentence += [item] if i == index else label_item(item=item)
                    Mix_Doc.append(mix_sentence)
            elif mix_type == 'random':
                random_index = random.randint(0, len(sentence) - 1)
                mix_sentence = list()
                for i, item in enumerate(sentence):
                    mix_sentence += [item] if i == random_index else label_item(item=item)
                Mix_Doc.append(mix_sentence)

    log('URI_Doc: %d, Lit_Doc: %d, Mix_Doc: %d' % (len(URI_Doc), len(Lit_Doc), len(Mix_Doc)))
    all_doc = URI_Doc + Lit_Doc + Mix_Doc
    if cfg('DOCUMENT', 'save_document') == 'yes':
        # Upstream reads this key and never acts on it. One sentence per line, before the shuffle.
        with open(os.path.join(cache_dir, 'document.txt'), 'w', encoding='utf-8') as f:
            for sentence in all_doc:
                if sentence:
                    f.write(' '.join(safe_token(t) for t in sentence) + '\n')
    log('Time for document construction: %s seconds' % (time.time() - start_time))
    random.shuffle(all_doc)

    start_time = time.time()
    if 'pre_train_model' not in config['MODEL'] or not os.path.exists(config['MODEL']['pre_train_model']):
        log('\nTrain the embedding model ...')
        model_ = gensim.models.Word2Vec(all_doc, **w2v_kwargs)
    else:
        log('\nFine-tune the pre-trained embedding model ...')
        model_ = gensim.models.Word2Vec.load(config['MODEL']['pre_train_model'])
        if len(all_doc) > 0:
            model_.min_count = int(config['MODEL']['min_count'])
            model_.build_vocab(all_doc, update=True)
            model_.train(all_doc, total_examples=model_.corpus_count, epochs=int(config['MODEL']['epoch']))

# Save model
model_.save(model_path)
log('Time for learning the embedding model: %s seconds' % (time.time() - start_time))
log('Vocabulary: %s tokens. Model saved to %s. Done!' % (format(len(model_.wv), ','), model_path))
