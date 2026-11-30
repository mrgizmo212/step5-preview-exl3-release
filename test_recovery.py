"""Regression checks for the protected-shard repair; no model execution is involved."""
from pathlib import Path
import json
import struct
import tempfile
import unittest

from publish import InvalidRelease
from recover import group_kind, packed_layout, read_header, rewrite_protected


def make_file(path, entries):
    header = {}
    data = bytearray()
    for key, raw in entries.items():
        start = len(data)
        data.extend(raw)
        header[key] = {"dtype": "U8", "shape": [len(raw)], "data_offsets": [start, len(data)]}
    header["__metadata__"] = {"format": "pt"}
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


class PackagingTests(unittest.TestCase):
    def test_owners_keep_the_correct_copy_when_duplicate_bytes_differ(self):
        embed = "model.embed_tokens.weight"
        mtp = "model.layers.92.eh_proj.weight"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for source_name, entries, keep, expected in (
                ("first", {embed: b"old", "norm": b"norm"}, ["norm"], b"norm"),
                ("last", {"head": b"head", mtp: b"old", embed: b"xyz"}, ["head", embed], b"headxyz"),
            ):
                src, dst = p / source_name, p / (source_name + "-repaired")
                make_file(src, entries)
                table, offset, metadata = read_header(src)
                owners = {key: table[key] for key in keep}
                rewrite_protected(src, dst, table, offset, metadata, owners)
                actual, new_offset, new_metadata = read_header(dst)
                self.assertEqual(set(actual), set(keep))
                self.assertEqual(new_metadata, metadata)
                self.assertEqual(dst.read_bytes()[new_offset:], expected)

    def test_incomplete_saved_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "weight"
            make_file(path, {"a": b"1234"})
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(InvalidRelease):
                read_header(path)

    def test_packed_projection_must_match_the_saved_bit_plan(self):
        key = "model.layers.1.self_attn.q_proj.weight"
        prefix = key.removesuffix(".weight")
        source = {key: {"shape": [16, 16]}}
        stored = {prefix + ".trellis": {"shape": [1, 1, 80], "data_offsets": [0, 160]},
                  prefix + ".suh": {"shape": [16], "dtype": "F16", "data_offsets": [160, 192]},
                  prefix + ".svh": {"shape": [16], "dtype": "F16", "data_offsets": [192, 224]},
                  prefix + ".mul1": {"shape": [], "dtype": "I32", "data_offsets": [224, 228]}}
        packed_layout(stored, source, {}, {"attention": 5})
        with self.assertRaises(InvalidRelease):
            packed_layout(stored, source, {}, {"attention": 4})
        self.assertEqual(group_kind("model.layers.92.self_attn.q_proj.weight")[0], "carry")


if __name__ == "__main__":
    unittest.main()
