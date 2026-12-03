import tempfile

import numpy as np
import torch

from deepsvg.difflib.tensor import SVGTensor
from deepsvg.svglib.geom import Bbox
from deepsvg.svglib.svg import SVG

BOS_TOKEN_ID = 196998
EOS_TOKEN_ID = 196999
PAD_TOKEN_ID = 151643
VOCAB_SIZE = 197000

MODEL_BASE_OFFSETS = {
    "8B": 152064,
    "4B": 151936,
}

# deepsvg/svglib/svg.py encodes fill colors relative to the 4B base offset.
_SVG_COLOR_BASE = 151936
_COLOR_RAW_START = 40010
_MAX_COLOR_TOKENS = 4098
_ARC_RAW_OFFSET = 44501
_ARC_PARAM_RANGE = 100


class SVGCodec:
    """Tokenizer/detokenizer between SVG XML strings and OmniSVG token sequences."""

    def __init__(self, model_size: str = "8B", bbox: int = 200):
        if model_size not in MODEL_BASE_OFFSETS:
            raise ValueError(f"Unsupported model_size: {model_size}")
        self.model_size = model_size
        self.bbox = bbox
        self.base_offset = MODEL_BASE_OFFSETS[model_size]

        self.cmd_move = self.base_offset + 3
        self.cmd_line = self.base_offset + 4
        self.cmd_curve = self.base_offset + 5
        self.cmd_arc = self.base_offset + 6
        self.cmd_close = self.base_offset + 7

        self.coord_start = self.base_offset + 8
        self.coord_end = self.coord_start + bbox * bbox
        self.color_start = self.base_offset + _COLOR_RAW_START + 1
        self.color_end = self.color_start + _MAX_COLOR_TOKENS
        self.arc_start = self.base_offset + _ARC_RAW_OFFSET
        self.arc_end = self.arc_start + _ARC_PARAM_RANGE

    def _coord_token(self, xy: np.ndarray) -> int:
        return self.coord_start + int(xy[0]) + int(xy[1]) * self.bbox

    def _token_to_xy(self, token: int) -> np.ndarray:
        idx = token - self.coord_start
        return np.array([idx % self.bbox, idx // self.bbox], dtype=np.int64)

    def _color_token_to_hex(self, token: int) -> str:
        rel = token - self.color_start
        if rel == 0:
            return "none"
        if rel == 1:
            return "currentColor"
        color_idx = rel - 2
        if color_idx < 0 or color_idx >= _MAX_COLOR_TOKENS:
            return "#808080"
        r = ((color_idx >> 8) & 0xF) * 17
        g = ((color_idx >> 4) & 0xF) * 17
        b = (color_idx & 0xF) * 17
        return f"#{r:02x}{g:02x}{b:02x}"

    def encode(self, svg_code: str) -> np.ndarray:
        with tempfile.NamedTemporaryFile("w", suffix=".svg", encoding="utf-8") as f:
            f.write(svg_code)
            f.flush()
            svg = SVG.load_svg(f.name)

        tensors, colors = svg.to_tensor(concat_groups=False, PAD_VAL=0)
        if not tensors:
            raise ValueError("Empty SVG")

        color_shift = (self.base_offset - _SVG_COLOR_BASE) + 1
        tokens = [BOS_TOKEN_ID]

        for path_tensor, color_tok in zip(tensors, colors):
            pts = torch.clamp(path_tensor.round().int(), min=0, max=self.bbox - 1)
            for i, cmd_row in enumerate(pts):
                cmd = int(cmd_row[0].item())
                start_pos = cmd_row[6:8].numpy()
                ctrl1 = cmd_row[8:10].numpy()
                ctrl2 = cmd_row[10:12].numpy()
                end_pos = cmd_row[12:14].numpy()

                if cmd == 0:  # M
                    tokens.append(self.cmd_move)
                    tokens.append(self._coord_token(end_pos if i == 0 else start_pos))
                    tokens.append(self._coord_token(end_pos))
                elif cmd == 1:  # L
                    tokens.append(self.cmd_line)
                    tokens.append(self._coord_token(end_pos))
                elif cmd == 2:  # C
                    tokens.append(self.cmd_curve)
                    tokens.append(self._coord_token(ctrl1))
                    tokens.append(self._coord_token(ctrl2))
                    tokens.append(self._coord_token(end_pos))
                elif cmd == 3:  # A
                    radius = cmd_row[1:3].numpy()
                    tokens.append(self.cmd_arc)
                    tokens.append(self._coord_token(radius))
                    tokens.append(self.arc_start + int(cmd_row[3].item()))
                    tokens.append(self.arc_start + int(cmd_row[4].item()))
                    tokens.append(self.arc_start + int(cmd_row[5].item()))
                    tokens.append(self._coord_token(end_pos))
                elif cmd == 6:  # Z
                    tokens.append(self.cmd_close)
                    tokens.append(self._coord_token(end_pos))

            tokens.append(int(color_tok) + color_shift)

        tokens.append(EOS_TOKEN_ID)
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.min() < 0 or arr.max() >= VOCAB_SIZE:
            raise ValueError("Encoded tokens exceed vocabulary bounds")
        return arr

    def decode(self, token_ids) -> str:
        ids = [int(t) for t in token_ids]
        start = 1 if ids and ids[0] == BOS_TOKEN_ID else 0
        stop = ids.index(EOS_TOKEN_ID, start) if EOS_TOKEN_ID in ids[start:] else len(ids)
        body = ids[start:stop]

        # Filter to recognized SVG vocabulary tokens, matching OmniSVG decoding.
        filtered = [
            t for t in body
            if (self.cmd_move <= t < self.coord_start)
            or (self.coord_start <= t < self.color_start)
            or (self.color_start <= t < self.arc_start - 1)
            or (self.arc_start <= t < self.arc_end)
        ]

        svg_tensors = []
        color_tokens = []
        path_cmds = []

        def _xy(tok: int) -> np.ndarray:
            if self.coord_start <= tok < self.coord_end:
                return self._token_to_xy(tok)
            if self.arc_start <= tok < self.arc_end:
                v = tok - self.arc_start
                return np.array([v - 8, v - 8], dtype=np.int64)
            v = tok - self.base_offset - 8
            return np.array([v, v], dtype=np.int64)

        def _arc_val(tok: int) -> int:
            if self.arc_start <= tok < self.arc_end:
                return tok - self.arc_start
            if self.coord_start <= tok < self.coord_end:
                return int(self._token_to_xy(tok)[0]) + 8
            return tok - self.base_offset

        i = 0
        n = len(filtered)
        while i < n:
            tok = filtered[i]
            if tok == self.cmd_move:
                if i + 2 >= n:
                    break
                row = np.zeros(14, dtype=np.float32)
                row[0] = 0
                row[12:14] = _xy(filtered[i + 2])
                path_cmds.append(row)
                i += 3
            elif tok == self.cmd_line:
                if i + 1 >= n:
                    break
                row = np.zeros(14, dtype=np.float32)
                row[0] = 1
                row[12:14] = _xy(filtered[i + 1])
                path_cmds.append(row)
                i += 2
            elif tok == self.cmd_curve:
                if i + 3 >= n:
                    break
                row = np.zeros(14, dtype=np.float32)
                row[0] = 2
                row[8:10] = _xy(filtered[i + 1])
                row[10:12] = _xy(filtered[i + 2])
                row[12:14] = _xy(filtered[i + 3])
                path_cmds.append(row)
                i += 4
            elif tok == self.cmd_arc:
                if i + 5 >= n:
                    break
                row = np.zeros(14, dtype=np.float32)
                row[0] = 3
                row[1:3] = _xy(filtered[i + 1])
                row[3] = _arc_val(filtered[i + 2])
                row[4] = _arc_val(filtered[i + 3])
                row[5] = _arc_val(filtered[i + 4])
                row[12:14] = _xy(filtered[i + 5])
                path_cmds.append(row)
                i += 6
            elif tok == self.cmd_close:
                if i + 1 >= n:
                    break
                row = np.zeros(14, dtype=np.float32)
                row[0] = 6
                row[12:14] = _xy(filtered[i + 1])
                path_cmds.append(row)
                i += 2
            elif self.color_start <= tok < self.arc_start - 1:
                if path_cmds:
                    svg_tensors.append(torch.tensor(np.asarray(path_cmds)))
                    color_tokens.append(tok)
                    path_cmds = []
                i += 1
            else:
                i += 1

        if path_cmds:
            svg_tensors.append(torch.tensor(np.asarray(path_cmds)))

        if not svg_tensors:
            raise ValueError("No valid paths in token sequence")

        paths = []
        for idx, path_tensor in enumerate(svg_tensors):
            try:
                svg_t = SVGTensor.from_data(path_tensor)
                svg_obj = SVG.from_tensor(svg_t.data, viewbox=Bbox(self.bbox))
                fill = self._color_token_to_hex(color_tokens[idx]) if idx < len(color_tokens) else "none"
                for group in svg_obj:
                    group.color = fill
                    group.stroke_color = "none"
                svg_obj.fill_(True)
                paths.append(svg_obj)
            except Exception:
                continue

        if not paths:
            raise ValueError("Failed to reconstruct SVG paths")

        path_groups = list(paths[0].svg_path_groups)
        for p in paths[1:]:
            path_groups.extend(p.svg_path_groups)
        return SVG(path_groups, viewbox=Bbox(self.bbox)).to_str()
