"""Preserve native contacts and the reset ABI for independent scoring."""
import gzip
import hashlib
import shutil

from .observations import PUBLIC_KEYS, require_ready


def reset_audit(packet):
    require_ready(packet["ready"],packet["public"]["t"])
    assert set(packet["public"])==PUBLIC_KEYS
    return {"generation":packet["generation"],"ready":packet["ready"],"time":packet["public"]["t"],
            "public_keys":sorted(packet["public"]),"min_sector_m":min(packet["public"]["sectors"]),
            "max_sector_m":max(packet["public"]["sectors"])}


def archive_contacts(directory):
    for src in directory.glob("engine-*/contacts.csv"):
        compressed=src.with_suffix(".csv.gz")
        with src.open("rb") as data,gzip.open(compressed,"wb",compresslevel=2) as dest:
            shutil.copyfileobj(data,dest)
        with src.open("rb") as raw,gzip.open(compressed,"rb") as restored:
            hashes=[hashlib.sha256() for unused in range(2)]
            for stream,h in zip((raw,restored),hashes):
                for data in iter(lambda:stream.read(2**20),b""):
                    h.update(data)
            if hashes[0].digest()!=hashes[1].digest():
                raise IOError("contact compression changed the evidence")
        src.unlink()
