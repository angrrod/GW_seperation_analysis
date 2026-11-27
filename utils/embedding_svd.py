"""Shared configuration and cache identity for CPU preparation and GPU training."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re

from dingo.gw.training.embedding_svd_cache import EmbeddingSVDCache
from .paths import get_embedding_svd_cache_dir, get_waveform_dataset_path, get_asd_dataset_path


def resolve_embedding_inputs(settings):
    result = deepcopy(settings)
    result['data']['waveform_dataset_path'] = str(get_waveform_dataset_path())
    for stage in result['training'].values():
        stage['asd_dataset_path'] = str(get_asd_dataset_path())
    return result


def embedding_cache(settings):
    def identity(filename):
        path = Path(filename).resolve()
        stat = path.stat()
        return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    recipe = {
        'version': 1,
        'seed': int(os.environ.get('GW_EMBEDDING_SVD_SEED', '42')),
        'data': deepcopy(settings['data']),
        'svd': deepcopy(settings['model']['embedding_kwargs']['svd']),
        'batch_size': settings['training']['stage_0']['batch_size'],
        'waveform_file': identity(settings['data']['waveform_dataset_path']),
        'asd_file': identity(settings['training']['stage_0']['asd_dataset_path']),
    }
    return EmbeddingSVDCache(get_embedding_svd_cache_dir(), recipe)


def training_embedding_cache(settings, logger):
    """Optionally reuse an explicitly selected basis with a replaced waveform bank.

    Preparation always uses the full recipe hash. Only training may waive the
    waveform file identity check, and only when a signature is explicitly selected.
    All other recipe fields, including priors, domain, detectors and ASD identity,
    must still match. Legacy recipes cannot establish whether intrinsic waveform
    settings changed; selecting a basis asserts that the replacement bank uses the
    same waveform distribution.
    """
    current = embedding_cache(settings)
    signature = os.environ.get('GW_EMBEDDING_SVD_SIGNATURE', '')
    if not signature:
        return current
    if not re.fullmatch(r'[0-9a-f]{64}', signature):
        raise ValueError('GW_EMBEDDING_SVD_SIGNATURE must be a 64-character SHA256 hash.')
    directory = get_embedding_svd_cache_dir() / signature
    saved_recipe = json.loads((directory / 'recipe.json').read_text())
    selected = EmbeddingSVDCache(get_embedding_svd_cache_dir(), saved_recipe)
    if selected.signature != signature:
        raise ValueError(f'Embedding recipe does not match directory hash: {directory}')
    expected = deepcopy(current.recipe)
    saved = deepcopy(saved_recipe)
    expected.pop('waveform_file', None)
    saved.pop('waveform_file', None)
    differing = sorted(key for key in expected.keys() | saved.keys()
                       if expected.get(key) != saved.get(key))
    if differing:
        raise ValueError(f'Selected embedding SVD is incompatible with training; '
                         f'differing recipe fields: {", ".join(differing)}. '
                         f'Cache: {directory}')
    logger.info('Explicitly selected embedding SVD cache: %s', directory)
    if current.recipe['waveform_file'] != saved_recipe['waveform_file']:
        logger.warning(
            'Reusing embedding SVD with a different waveform-bank identity. '
            'Preparation bank: %s; training bank: %s. '
            'The selected basis assumes the same intrinsic waveform distribution; '
            'this legacy recipe cannot verify that assumption.',
            saved_recipe['waveform_file'], current.recipe['waveform_file'])
    return selected
