"""Compile card and audio batches without copying raw audio per rule."""
import numpy as np
import torch

from .span_audio_collate import _cnn_length, acoustic_frame_count


class MenuInputs:
    """One validated audio span per recording and one token layout per rule tile."""

    def __init__(self, recording, options):
        self.recording = recording
        self.audio = options['audio_token_id']
        self.marker = options['decision_token_id']
        self.pad = options['pad_token_id']
        self.chunk = options['audio_chunk_size']
        window = options['audio_infer_window']
        ids = (self.audio, self.marker, self.pad)
        if (not all(type(x) is int and x >= 0 for x in ids) or len(set(ids)) != len(ids)
                or type(self.chunk) is not int or self.chunk != 100 or type(window) is not int
                or window <= 0 or window % self.chunk):
            raise ValueError('unsupported Stage2 input layout')
        self._audio_lengths = {}
        self._tiles = {}
        self._audio_signature = None

    def _length(self, row):
        if row not in self._audio_lengths:
            inp, projected = self.recording(row)
            ids = inp['input_ids']
            if (ids.device.type != 'cpu'
                    or ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1
                    or not (ids == self.audio).all()):
                raise ValueError('compacted menus require the original pack audio placeholder span')
            length = ids.numel()
            if 'projected_audio' in inp:
                expected = inp['projected_audio'].shape[0]
                signature = (projected.shape[-1], projected.dtype)
            else:
                f, m = inp['input_features'], inp['input_features_mask']
                if f.device.type != 'cpu' or m.device.type != 'cpu':
                    raise ValueError('original processor tensors must be on the host')
                full, tail = divmod(acoustic_frame_count(f, m, self.chunk), self.chunk)
                expected = full * _cnn_length(self.chunk) + _cnn_length(tail)
                signature = (f.shape[1], f.dtype, m.dtype, projected.shape[-1], projected.dtype)
            if (projected.ndim != 2 or not projected.is_floating_point()
                    or expected != length
                    or projected.shape[0] != length):
                raise ValueError('projected recordings must match the frozen acoustic span and dtype')
            if self._audio_signature is not None and self._audio_signature != signature:
                raise ValueError('projected recordings must match the frozen acoustic span and dtype')
            self._audio_signature = signature
            self._audio_lengths[row] = length
        return self._audio_lengths[row]

    def _layout(self, tile):
        if tile not in self._tiles:
            prefix, suffix = tile
            if any(t.ndim != 1 or t.dtype != torch.long or t.device.type != 'cpu'
                   or (t < 0).any() or (t == self.audio).any() for t in tile):
                raise ValueError('rule tokens must not include audio placeholders')
            marker = np.flatnonzero(suffix.numpy() == self.marker)
            if (prefix == self.marker).any() or len(marker) != 1:
                raise ValueError('one decision marker after audio required')
            self._tiles[tile] = prefix.numpy(), suffix.numpy(), int(marker[0])
        return self._tiles[tile]

    def prepare(self, rows):
        # Keep the acoustic stream on its original independent tower path.
        # Only text and already-projected frames are batched together here.
        layout = [(int(row), self._length(int(row)), *self._layout(tile)) for row, tile in rows]
        lengths = np.fromiter((len(pre) + n + len(post) for _, n, pre, post, _ in layout),
                              dtype=np.int64, count=len(layout))
        width = int(lengths.max())
        tokens = np.full((len(layout), width), self.pad, dtype=np.int64)
        marker = np.empty((len(layout), 1), dtype=np.int64)
        positions = np.arange(width)
        mask = positions[None, :] < lengths[:, None]
        total_audio = sum(n for _, n, _, _, _ in layout)
        slots = np.empty(total_audio, dtype=np.int64)
        gather = np.empty_like(slots)
        offsets, frame_offset, cursor = {}, 0, 0
        for i, (row, n, pre, post, pos) in enumerate(layout):
            a, b = len(pre), len(pre) + n
            tokens[i, :a], tokens[i, a:b], tokens[i, b:lengths[i]] = pre, self.audio, post
            marker[i, 0] = b + pos
            if row not in offsets:
                offsets[row] = frame_offset
                frame_offset += n
            slots[cursor:cursor+n] = i * width + positions[a:b]
            gather[cursor:cursor+n] = offsets[row] + positions[:n]
            cursor += n
        packed = dict(input_ids=torch.from_numpy(tokens),
                      attention_mask=torch.from_numpy(mask.astype(np.int64)),
                      position_ids=torch.from_numpy(np.where(mask, positions, 0)))
        return packed, torch.from_numpy(marker), (tuple(offsets), torch.from_numpy(gather), torch.from_numpy(slots))
