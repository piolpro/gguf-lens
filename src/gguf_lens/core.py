import json
import os
import os
import mmap
import struct

VALUE_FORMATS = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
TYPE_BITS = {
    0: 32, 1: 16, 2: 8.5, 3: 8.5, 6: 6.5, 7: 6.5, 8: 8.0,
    9: 8.0, 10: 5.5, 11: 5.5, 12: 4.5, 13: 4.5, 14: 4.5,
    15: 4.5, 16: 8.0, 17: 8.0, 18: 8.0, 19: 8.0, 20: 16.0,
}
TYPE_NAMES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"BF16"}

class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0
    def read(self, fmt):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise ValueError("truncated GGUF file")
        out = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return out[0] if len(out) == 1 else out
    def string(self):
        length = self.read("<Q")
        if self.pos + length > len(self.data):
            raise ValueError("truncated GGUF string")
        raw = self.data[self.pos:self.pos+length]
        self.pos += length
        return raw.decode("utf-8", "replace")
    def value(self, value_type):
        if value_type == 8:
            return self.string()
        if value_type == 9:
            item_type = self.read("<I")
            count = self.read("<Q")
            return [self.value(item_type) for _ in range(count)]
        fmt_size = VALUE_FORMATS.get(value_type)
        if not fmt_size:
            raise ValueError("unsupported GGUF metadata type %r" % value_type)
        return self.read(fmt_size[0])


def estimate_tensor_bytes(dimensions, ggml_type):
    count = 1
    for dim in dimensions:
        count *= int(dim)
    bits = TYPE_BITS.get(ggml_type, 32)
    return int((count * bits + 7) // 8)


def inspect_bytes(data):
    reader = Reader(data)
    if len(data) < 24 or reader.read("<4s") != b"GGUF":
        raise ValueError("not a GGUF file")
    version = reader.read("<I")
    tensor_count = reader.read("<Q")
    metadata_count = reader.read("<Q")
    metadata = {}
    for _ in range(metadata_count):
        key = reader.string()
        value_type = reader.read("<I")
        metadata[key] = reader.value(value_type)
    tensors = []
    total_bytes = 0
    for _ in range(tensor_count):
        name = reader.string()
        n_dims = reader.read("<I")
        dimensions = [reader.read("<Q") for _ in range(n_dims)]
        ggml_type = reader.read("<I")
        offset = reader.read("<Q")
        size = estimate_tensor_bytes(dimensions, ggml_type)
        total_bytes += size
        tensors.append({"name": name, "dimensions": dimensions, "type": TYPE_NAMES.get(ggml_type, str(ggml_type)), "offset": offset, "estimated_bytes": size})
    return {
        "version": version,
        "metadata": metadata,
        "architecture": metadata.get("general.architecture", "unknown"),
        "model_name": metadata.get("general.name", "unknown"),
        "tensor_count": tensor_count,
        "estimated_weight_bytes": total_bytes,
        "estimated_weight_gib": total_bytes / (1024 ** 3),
        "tensors": tensors,
    }


def inspect_gguf(path):
    with open(path, "rb") as handle:
        if os.fstat(handle.fileno()).st_size < 24:
            raise ValueError("not a GGUF file")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return inspect_bytes(data)


def summarize(report):
    return {
        "architecture": report["architecture"],
        "model_name": report["model_name"],
        "tensor_count": report["tensor_count"],
        "estimated_weight_gib": round(report["estimated_weight_gib"], 3),
        "gguf_version": report["version"],
    }
