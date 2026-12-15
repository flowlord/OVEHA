from pathlib import Path
from queue import Queue, Empty
from threading import Thread, Event
from collections import defaultdict
from datetime import datetime
import hashlib
import os
import shutil
import tempfile
import tkinter as tk
from tkinter import ttk
import numpy as np
from colorama import just_fix_windows_console, Fore, Style

ROOT = Path(__file__).resolve().parent
DF = ROOT / "DF"
DR = ROOT / "DR"
events = Queue()
stop = Event()
just_fix_windows_console()


def log(level, message):
    color = {"ERROR": Fore.RED, "WARN": Fore.YELLOW, "OK": Fore.GREEN}.get(level, Fore.CYAN)
    print(f"{color}{datetime.now():%H:%M:%S} [{level}] {message}{Style.RESET_ALL}", flush=True)


def devices():
    try:
        import cupy as cp
        cp.arange(8).argsort().get()
        yield cp
    except Exception as exc:
        log("WARN", f"CUDA unavailable: {exc}")
    yield np


def train(words):
    transitions = defaultdict(list)
    for word in sorted(words):
        padded = b"^^" + word
        for i in range(len(word)):
            transitions[padded[i:i+2]].append(padded[i+2])
    # Each context has a probability table weighted by observed frequencies.
    table = np.zeros((128 * 128, 1024), dtype=np.uint8)
    for (a, b), values in transitions.items():
        counts = np.bincount(values, minlength=128).cumsum()
        table[a * 128 + b] = np.searchsorted(counts, (np.arange(1024) + .5) * len(values) / 1024)
    return table


def candidates(xp, table, minimum, maximum):
    size = 65536
    state = xp.full(size, 94 * 128 + 94, dtype=xp.int32)
    lengths = xp.random.randint(minimum, maximum + 1, size=size)
    result = xp.zeros((size, maximum), dtype=xp.uint8)
    for i in range(maximum):
        letter = table[state, xp.random.randint(0, 1024, size=size)]
        result[:, i] = xp.where(i < lengths, letter, 0)
        state = (state % 128) * 128 + letter
    if xp is not np:
        result, lengths = result.get(), lengths.get()
    samples = result.view(f"S{maximum}").ravel()
    return samples[np.char.str_len(samples) == lengths].tolist()


def build_pool(xp, source, table, minimum, maximum):
    table = xp.asarray(table)
    pool = set()
    for _ in range(200):
        if stop.is_set():
            return None
        pool.update(candidates(xp, table, minimum, maximum))
        pool.difference_update(source)
        if len(pool) >= 2 * len(source):
            return np.array([word + b"\n" for word in pool], dtype=f"S{maximum + 1}")
    raise ValueError("Too few unique fictional words. Check EN.txt.")


def publish(data):
    target = DF / (hashlib.sha512(data).hexdigest() + ".txt")
    if target.exists():
        return None
    with tempfile.NamedTemporaryFile(dir=DF, delete=False, suffix=".part") as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        if os.name == "nt":
            temp.rename(target)
        else:
            os.link(temp, target)
        return target
    except FileExistsError:
        return None
    finally:
        temp.unlink(missing_ok=True)


def generate(total, minimum, maximum):
    done = 0
    try:
        DF.mkdir(exist_ok=True)
        source = set((DR / "EN.txt").read_bytes().lower().splitlines())
        if len(source) < 1000 or not all(w.isalpha() for w in source):
            raise ValueError("Expected an English word list in EN.txt.")
        count = len(source)
        log("INFO", f"Training trigrams on {count:,} words. Output: {DF}")
        table = train(source)
        for xp in devices():
            device = "CPU" if xp is np else "NVIDIA CUDA"
            log("INFO", f"Generating fictional vocabulary on {device}")
            events.put((device, done, DF))
            try:
                log("INFO", f"Word length: {minimum} to {maximum} letters")
                pool = build_pool(xp, source, table, minimum, maximum)
                if pool is None:
                    break
                rng = xp.random.default_rng() if xp is np else xp.random
                estimate = count * float(np.char.str_len(pool).mean()) * (total - done)
                log("INFO", f"Estimated remaining output: {estimate / 1e6:.1f} MB")
                while done < total and not stop.is_set():
                    if done % 10 == 0 and shutil.disk_usage(DF).free < 128 * 1024**2:
                        raise OSError("Low disk space. Completed files retained.")
                    indices = rng.permutation(len(pool))[:count]
                    if xp is not np:
                        indices = indices.get()
                    data = pool[indices].tobytes().replace(b"\x00", b"")
                    path = publish(data)
                    if path is None:
                        continue
                    done += 1
                    if done == 1 or done % 10 == 0:
                        log("OK", f"{done:,}/{total:,} | {device} | {path.name}")
                    events.put((device, done, DF))
                break
            except Exception as exc:
                if xp is np or isinstance(exc, OSError):
                    raise
                log("WARN", f"CUDA failed: {exc}. Switching to CPU.")
        label = "Complete" if done == total else "Stopped"
        log("OK", f"{label} | {done:,} dictionaries saved")
        events.put((label, done, DF))
    except Exception as exc:
        log("ERROR", str(exc))
        events.put((str(exc), -1, DF))


import re
import unicodedata
from tkinter import filedialog, messagebox
from zipfile import ZipFile, ZIP_DEFLATED

TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
HASH_FILE = re.compile(r"[a-f0-9]{128}\.txt")
NAMES = set("alexey alice bob john james mary peter david michael sarah smith paris london grenoble france england america".split())


def normalize(word):
    return unicodedata.normalize("NFC", word).casefold().replace("’", "'")


def detect(text):
    matches = list(TOKEN.finditer(text))
    wanted = {normalize(m[0]) for m in matches}
    index = {}
    names = NAMES.copy()
    for path in sorted(DR.glob("*.txt")):
        with path.open(encoding="utf-8-sig") as file:
            for line, raw in enumerate(file, 1):
                word = raw.strip()
                key = normalize(word)
                if key not in wanted:
                    continue
                if path.stem.lower() == "names":
                    names.add(key)
                else:
                    index.setdefault(key, {}).setdefault(path.stem, line)
    found = []
    for m in matches:
        word = m[0]
        key = normalize(word)
        prefix = text[max(0, m.start()-64):m.start()].rstrip(' \t"“(« ')
        initial = not prefix or prefix.endswith((".", "!", "?", "\n"))
        proper = (word.istitle() and (key in names or not initial)) or (
            not word.islower() and not word.isupper() and not word.istitle())
        if word.isupper() and key in names:
            proper = True
        if key == "i" and word == "I":
            proper = False
        if proper or key not in index:
            log("INFO", f"Skipped {word!r} at character {m.start()+1}")
            continue
        found.append((m.span(), index[key]))
    scores = {}
    for _, languages in found:
        for language in languages:
            scores[language] = scores.get(language, 0) + 1
    best = max(scores.values(), default=0)
    return found, sorted(k for k in scores if scores[k] == best)


def manage(files, destination):
    temporary = None
    try:
        if destination:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
                temporary = Path(f.name)
            with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
                for number, path in enumerate(files, 1):
                    if stop.is_set():
                        return
                    archive.write(path, path.name)
                    events.put(("Exporting", number, DF))
            os.replace(temporary, destination)
        else:
            for number, path in enumerate(files, 1):
                if stop.is_set():
                    return
                path.unlink()
                events.put(("Deleting", number, DF))
        log("OK", f"{len(files)} dictionaries processed")
        events.put(("Complete", len(files), DF))
    except Exception as exc:
        log("ERROR", str(exc))
        events.put((str(exc), -1, DF))
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def main():
    root = tk.Tk()
    root.title("OVEHA  V1.5")
    root.geometry("630x490")
    root.minsize(540, 450)
    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True, padx=14, pady=14)
    panel = ttk.Frame(tabs, padding=18)
    editor = ttk.Frame(tabs, padding=18)
    tabs.add(panel, text=" E1  /  Dictionaries ")
    tabs.add(editor, text=" Encryption ")
    ttk.Label(panel, text="Fictional dictionaries", font=("Segoe UI", 17, "bold")).pack(anchor="w")
    row = ttk.Frame(panel)
    row.pack(fill="x", pady=12)
    ttk.Label(row, text="Quantity (3 to 10,000)").pack(side="left")
    quantity = ttk.Entry(row, width=9)
    quantity.insert(0, "3")
    quantity.pack(side="left", padx=12)
    lengths = ttk.Frame(panel)
    lengths.pack(fill="x", pady=(0, 10))
    ttk.Label(lengths, text="Minimum letters").pack(side="left")
    lower = ttk.Spinbox(lengths, from_=4, to=32, width=5)
    lower.set(4)
    lower.pack(side="left", padx=10)
    ttk.Label(lengths, text="Maximum letters").pack(side="left")
    upper = ttk.Spinbox(lengths, from_=6, to=32, width=5)
    upper.set(16)
    upper.pack(side="left", padx=10)
    ttk.Label(panel, text="For a fixed length, set both values to the same number (6–32).").pack(anchor="w", pady=(0, 12))
    progress = ttk.Progressbar(panel)
    progress.pack(fill="x")
    status = ttk.Label(panel, text="Ready   /   DF", wraplength=460)
    status.pack(anchor="w", pady=10)
    buttons = ttk.Frame(panel)
    buttons.pack(fill="x", side="bottom")
    busy = False

    def poll():
        nonlocal busy
        for _ in range(100):
            try:
                label, done, _ = events.get_nowait()
            except Empty:
                break
            if done >= 0:
                progress["value"] = done
            status.configure(text=label if done < 0 else f"{label}   {done:,} / {int(progress['maximum']):,}")
            if done < 0 or label in ("Complete", "Stopped"):
                busy = False
                tabs.tab(editor, state="normal")
                for widget in (quantity, lower, upper, export, delete, action):
                    widget.configure(state="normal")
                action.configure(text="Generate")
                return
        root.after(80, poll)

    def start(kind):
        nonlocal busy
        if busy:
            stop.set()
            action.configure(state="disabled")
            return
        if kind == "generate":
            value = quantity.get().strip()
            if not re.fullmatch("[0-9]{1,5}", value) or not 3 <= int(value) <= 10000:
                status.configure(text="Enter a whole number from 3 to 10,000.")
                quantity.focus_set()
                return
            total = int(value)
            bounds = [field.get().strip() for field in (lower, upper)]
            if not all(re.fullmatch("[0-9]{1,2}", s) for s in bounds):
                status.configure(text="Enter whole numbers for both word lengths.")
                return
            minimum, maximum = map(int, bounds)
            if not (4 <= minimum <= maximum <= 32 and maximum >= 6):
                status.configure(text="Use a minimum of 4–32 and a maximum of 6–32. Minimum cannot exceed maximum.")
                return
            target, args = generate, (total, minimum, maximum)
        else:
            try:
                files = [p for p in DF.glob("*.txt") if HASH_FILE.fullmatch(p.name)
                         and not p.is_symlink() and p.is_file()]
            except OSError as exc:
                status.configure(text=str(exc))
                return
            total = len(files)
            if not total:
                status.configure(text="No fictional dictionaries in DF.")
                return
            destination = None
            if kind == "delete":
                if not messagebox.askyesno("Permanent deletion",
                        f"Permanently delete {total:,} fictional dictionaries from {DF}?\nThis cannot be undone.",
                        icon="warning", default="no"):
                    return
            else:
                name = filedialog.asksaveasfilename(defaultextension=".ove",
                       filetypes=[("OVEHA archive", "*.ove")], initialfile="dictionaries.ove")
                if not name:
                    return
                destination = Path(name)
                if destination.suffix.lower() != ".ove":
                    status.configure(text="Choose a filename ending in .ove.")
                    return
            target, args = manage, (files, destination)
        stop.clear()
        busy = True
        tabs.tab(editor, state="disabled")
        progress.configure(maximum=total, value=0)
        status.configure(text="Preparing…")
        for widget in (quantity, lower, upper, export, delete):
            widget.configure(state="disabled")
        action.configure(text="Stop", state="normal" if kind == "generate" else "disabled")
        Thread(target=target, args=args).start()
        root.after(80, poll)

    action = tk.Button(buttons, text="Generate", command=lambda: start("generate"),
                       bg="#9e005d", fg="#efffb6", relief="flat", padx=18, pady=6)
    action.pack(side="right")
    export = ttk.Button(buttons, text="Export .ove", command=lambda: start("export"))
    export.pack(side="left")
    delete = ttk.Button(buttons, text="Delete dictionaries", command=lambda: start("delete"))
    delete.pack(side="left", padx=8)

    text_panel(editor, tabs, panel)
    reader = ttk.Frame(tabs, padding=18)
    tabs.add(reader, text=" Decryption ")
    text_panel(reader, tabs, panel, decoding=True)
    root.protocol("WM_DELETE_WINDOW", lambda: (stop.set(), root.destroy()))
    root.mainloop()


import json
import secrets
import pyperclip


def encrypt(text):
    tokens = list(TOKEN.finditer(text))
    found, preferred = detect(text)
    if not found:
        return text, "0 dictionaries used"
    files = [p for p in DF.glob("*.txt") if HASH_FILE.fullmatch(p.name)
             and p.is_file() and not p.is_symlink()]
    if len(files) < len(found):
        raise ValueError(f"Need {len(found)} dictionaries. Found {len(files)} in DF. "
                         f"Generate {len(found)-len(files)} more or at least 3 per batch.")
    selected = secrets.SystemRandom().sample(files, len(found))
    positions = {m.span(): i for i, m in enumerate(tokens, 1)}
    keys = ROOT / "keys"
    keys.mkdir(exist_ok=True)
    name = datetime.now().strftime("key_%Y%m%d_%H%M%S_") + secrets.token_hex(4) + ".ove"
    target = keys / name
    parts, order = [], []
    cursor = 0
    with tempfile.NamedTemporaryFile(dir=keys, suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            for (span, languages), path in zip(found, selected):
                if stop.is_set():
                    raise InterruptedError("Encryption stopped.")
                start, end = span
                language = next((lang for lang in preferred if lang in languages), min(languages))
                line = languages[language]
                data = path.read_bytes()
                if hashlib.sha512(data).hexdigest() != path.stem:
                    raise ValueError(f"SHA-512 mismatch in DF/{path.name[:12]}…")
                offset = 0
                for _ in range(line - 1):
                    offset = data.find(b"\n", offset) + 1
                    if not offset:
                        raise ValueError(f"Missing line {line} in {path.name[:12]}…")
                limit = data.find(b"\n", offset)
                word = data[offset:limit if limit >= 0 else None].strip().decode("utf-8")
                if not word.isalpha():
                    raise ValueError(f"Invalid dictionary entry on line {line}.")
                original = text[start:end]
                if original.isupper() and len(original) > 1:
                    word = word.upper()
                elif original[0].isupper():
                    word = word.capitalize()
                parts.extend((text[cursor:start], word))
                cursor = end
                archive.writestr(path.name, data)
                order.append(dict(position=positions[span], dictionary=path.name,
                                  language=language, uppercase=[i for i,c in enumerate(original) if c.isupper()]))
            parts.append(text[cursor:])
            output = "".join(parts)
            manifest = dict(version=1, word_count=len(tokens), order=order,
                            output_sha512=hashlib.sha512(output.encode()).hexdigest())
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    log("OK", f"{len(order)} dictionaries saved in {target}")
    return output, f"{len(order)} dictionaries used   |   keys/{name}"


def decrypt(text, key):
    tokens = list(TOKEN.finditer(text))
    parts = []
    cursor = 0
    sources = {}
    with ZipFile(key) as archive:
        if "manifest.json" not in archive.namelist():
            raise ValueError("Select a message key from keys, not a dictionary export.")
        if archive.getinfo("manifest.json").file_size > 16_000_000:
            raise ValueError("Key manifest too large.")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("version") != 1 or not manifest.get("order"):
            raise ValueError("Unsupported key format.")
        if (len(tokens) != manifest["word_count"] or
                hashlib.sha512(text.encode()).hexdigest() != manifest["output_sha512"]):
            raise ValueError("Text and key do not match. Check spaces and line breaks.")
        languages = {p.stem: p for p in DR.glob("*.txt")}
        for item in manifest["order"]:
            position = item["position"]
            if not 1 <= position <= len(tokens):
                raise ValueError("Invalid word position.")
            token = tokens[position - 1]
            if token.start() < cursor:
                raise ValueError("Invalid dictionary order.")
            name = item["dictionary"]
            if not HASH_FILE.fullmatch(name) or archive.getinfo(name).file_size > 64_000_000:
                raise ValueError("Invalid dictionary in key.")
            data = archive.read(name)
            if hashlib.sha512(data).hexdigest() != name[:-4]:
                raise ValueError("Damaged dictionary in key.")
            needle = b"\n" + token[0].lower().encode() + b"\n"
            rows = b"\n" + data.replace(b"\r\n", b"\n") + b"\n"
            offset = rows.find(needle)
            if offset < 0:
                raise ValueError(f"Cannot restore word {position}.")
            line = rows.count(b"\n", 0, offset)
            lang = item["language"]
            if lang not in languages:
                raise ValueError(f"Missing DR/{lang}.txt")
            if lang not in sources:
                sources[lang] = languages[lang].read_text(encoding="utf-8-sig").splitlines()
            word = sources[lang][line].strip().lower()
            caps = set(item["uppercase"])
            restored = "".join(c.upper() if i in caps else c for i, c in enumerate(word))
            parts.extend((text[cursor:token.start()], restored))
            cursor = token.end()
    parts.append(text[cursor:])
    return "".join(parts), f"Decrypted with {key.name}"


def text_panel(editor, tabs, panel, decoding=False):
    key = None
    count = ttk.Label(editor)
    count.pack(anchor="w")
    entry = tk.Text(editor, height=4, wrap="word", undo=True, font=("Segoe UI", 12))
    entry.pack(fill="both", expand=True, pady=8)
    bar = ttk.Frame(editor)
    bar.pack(fill="x")
    output = tk.Text(editor, height=4, wrap="word", state="disabled", font=("Segoe UI", 12))
    output.pack(fill="both", expand=True, pady=8)
    message = ttk.Label(editor, wraplength=480)
    message.pack(anchor="w")
    results = Queue()

    def display(value):
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.insert("1.0", value)
        output.configure(state="disabled")
        copy.configure(state="normal" if value else "disabled")

    def changed(event=None):
        if event and not entry.edit_modified():
            return
        entry.edit_modified(False)
        words = len(TOKEN.findall(entry.get("1.0", "end-1c")))
        title = "Encrypted text" if decoding else "Original text"
        count.configure(text=f"{title}    /    {words} words")
        button.configure(state="normal" if words else "disabled")
        display("")
        message.configure(text="")

    def worker(text):
        try:
            results.put(decrypt(text, key) if decoding else encrypt(text))
        except Exception as exc:
            log("ERROR", str(exc))
            results.put(("", str(exc)))

    def finish():
        try:
            value, info = results.get_nowait()
        except Empty:
            editor.after(100, finish)
            return
        entry.configure(state="normal")
        if decoding:
            paste.configure(state="normal")
        else:
            tabs.tab(panel, state="normal")
        button.configure(state="normal")
        display(value)
        message.configure(text=info)

    def start():
        nonlocal key
        if decoding:
            path = filedialog.askopenfilename(title="Select message key",
                initialdir=ROOT / "keys", filetypes=[("OVEHA key", "*.ove")])
            if not path:
                return
            key = Path(path)
            paste.configure(state="disabled")
        else:
            stop.clear()
            tabs.tab(panel, state="disabled")
        text = entry.get("1.0", "end-1c")
        display("")
        entry.configure(state="disabled")
        button.configure(state="disabled")
        message.configure(text="Decrypting…" if decoding else "Checking words and preparing the key…")
        Thread(target=worker, args=(text,)).start()
        editor.after(100, finish)

    def copy_output():
        value = output.get("1.0", "end-1c")
        try:
            pyperclip.copy(value)
        except pyperclip.PyperclipException:
            editor.clipboard_clear()
            editor.clipboard_append(value)
        copy.configure(text="Copied")
        editor.after(1400, lambda: copy.configure(text="Copy"))

    def paste_text():
        try:
            value = editor.clipboard_get()
        except tk.TclError:
            message.configure(text="No text in the clipboard.")
            return
        entry.replace("1.0", "end-1c", value.replace("\r\n", "\n"))
        entry.focus_set()

    if decoding:
        paste = ttk.Button(bar, text="Paste", command=paste_text)
        paste.pack(side="left", padx=(0, 8))
    button = tk.Button(bar, text="Decrypt…" if decoding else "Encrypt", command=start, bg="#9e005d",
                       fg="#efffb6", relief="flat", padx=20, pady=6)
    button.pack(side="left")
    copy = ttk.Button(bar, text="Copy", command=copy_output)
    copy.pack(side="right")
    entry.bind("<<Modified>>", changed)
    changed()


if __name__ == "__main__":
    main()
