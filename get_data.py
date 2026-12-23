"""Fetch only course files at the revision used in the experiments."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REVISION = "1347d27bbeef34551cee8e9ac4983541487af2f4"
SOURCE = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{REVISION}/homeworks/hw03_lora_tools/data/"
SHA256 = {
    "dev.jsonl": "a602738888273e8690a75e2e3427a115d45112cad1800374749c568d78b905db",
    "test_inputs.jsonl": "b3ae1cc7d8a05f19eea416c3c41d112c1a41a98320abdbdb6c7eca3adeeee1fa",
    "train.jsonl": "57690995b6177670a1ad524a2a8b8d0f0a6db6ad58d401b0c92ed262c6c32c1b",
}


def main():
    Path("data").mkdir(exist_ok=True)
    for name, digest in SHA256.items():
        path = Path("data") / name
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(SOURCE + name, timeout=90) as response:
                content = response.read()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"{path}: wrong SHA256; check the file before replacing it.")
        if not path.exists():
            path.write_bytes(content)
        print(path, len(content.splitlines()), "OK")


if __name__ == "__main__":
    main()
