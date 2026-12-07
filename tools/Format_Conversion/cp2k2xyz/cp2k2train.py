#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cp2k2train.py -- batch structures -> CP2K single points -> train.xyz (NEP / GPUMD)

One round trip: take a batch of structures, run one CP2K single-point
calculation per structure, and write the energies, forces and virials back
as a single training file.

    structures.xyz                  input: multi-frame extended XYZ
         |
         |  one CP2K template per frame (only PROJECT / &CELL / &COORD change)
         v
    <workdir>/frame_0000.inp ...    one input per frame
         |
         |  parallel runs, each job pinned to its own physical cores
         v
    <workdir>/frame_0000.inp.out    one output per frame
         |
         |  parse ENERGY / FORCES / STRESS, convert units
         v
    <workdir>/train.xyz             output: NEP / GPUMD training format

The template is authoritative
-----------------------------
Only three things are replaced; everything else in the template (basis sets,
potentials, functional, SCF settings, print blocks, ...) is kept verbatim:

    PROJECT <name>            ->  PROJECT frame_0007
    &CELL  A / B / C lines    ->  the frame cell
    &COORD ... &END COORD     ->  the frame atoms

So a new system or a different functional only needs a different template.
Use --check to verify that a template has everything the parser needs.

Defaults (nothing has to be configured)
---------------------------------------
* CP2K binary : $CP2K_BIN, then PATH, then a bounded search (depth 4) under
                $CP2K_ROOT, $CP2K_SEARCH_PATH, /opt, /usr/local and $HOME,
                trying cp2k.popt -> cp2k.psmp -> cp2k.ssmp -> cp2k.sopt ->
                cp2k -> *.exe; the first hit wins (--cp2k-names changes it)
* data dir    : $CP2K_DATA_DIR, then <cp2k prefix>/data and its parent,
                then /opt/cp2k/data and /usr/share/cp2k/data
                (a directory that contains BASIS_MOLOPT)
* env script  : $CP2K_ENV, then cp2k_env / setup_env.sh next to the binary
* libraries   : <prefix>/lib(64) is added to LD_LIBRARY_PATH automatically
                (DYLD_LIBRARY_PATH on macOS)
* MPI         : mpirun -> mpiexec -> srun; an ssmp/sopt build switches to
                a single process with OpenMP threads
* parallelism : one job using every physical core; --ntasks N splits it into
                N jobs, each pinned to a disjoint set of physical cores.  An
                explicit --cores is reduced automatically when the jobs would
                otherwise share a core (--allow-oversubscribe keeps it)
* pinning     : jobs are confined with taskset, MPI binding is switched off
                (--bind-to none) and every MPI rank pins itself to one CPU of
                its own job through <workdir>/pin_rank.sh.  This is needed
                because e.g. Open MPI 5 with --bind-to core ignores a taskset
                mask and re-binds ranks across the whole machine, so several
                jobs would silently share cores and run ~10x slower
* queue order : cheapest frames first (atoms x cell volume)
* net force   : mean force is removed so that sum(F) = 0 (--keep-net-force
                disables it); CP2K leaves a small drift of order 0.01 eV/A
                per atom that does not depend on EPS_SCF
* train.xyz   : rewritten every 100 finished frames (--update-every)
* wavefunction: *-RESTART.wfn is deleted after each successful frame to save
                disk space (--keep-wfn keeps it, e.g. for a later tighter
                restart); each file is about 14 MB
* rank logs   : CP2K writes one <frame>_localLog_p<rank>.out per MPI rank;
                they are not data and are deleted automatically
* train.xyz   : written next to the input XYZ (same directory) by default,
                not inside the workdir that holds the .inp/.out files; give
                an explicit --out (a path) to override
* template    : if -t is omitted and exactly one .inp sits in the current
                directory, that file is used

Output location
---------------
    <dir of structures.xyz>/train.xyz     <- default
    <workdir>/frame_*.inp / .out          <- calculation files stay here
    <workdir>/cp2k2train.log              <- one line per frame

Output format
-------------
    N
    Lattice="ax ay az bx by bz cx cy cz" Properties=species:S:1:pos:R:3:forces:R:3
    energy=<eV> virial="9 numbers" pbc="T T T" config_type="cp2k2xyz" frame=17
    O   x  y  z  fx  fy  fz
    ...

    energy  eV    = hartree     * 27.211386245988
    force   eV/A  = hartree/bohr * 51.4220674763
    virial  eV    = stress[GPa] * volume[A^3] / 160.2176634

CP2K prints the stress with compression positive, which is exactly GPUMD's
virial convention, so no sign change is needed.  Only SCF-converged frames
are written unless --all is given.

Typical use
-----------
    # on a new machine: check, rehearse, try two frames, then run everything
    python3 cp2k2train.py s.xyz -t t.inp --check
    python3 cp2k2train.py s.xyz -t t.inp --limit 2 --dry-run
    python3 cp2k2train.py s.xyz -t t.inp --limit 2
    python3 cp2k2train.py s.xyz -t t.inp

    # only re-parse finished outputs (no input file, no template needed)
    python3 cp2k2train.py --workdir run --convert-only

    # four jobs, an explicit binary, a custom search order
    python3 cp2k2train.py s.xyz -t t.inp --ntasks 4
    python3 cp2k2train.py s.xyz -t t.inp --ntasks 4 --cores 24
    python3 cp2k2train.py s.xyz -t t.inp --cp2k-bin /opt/cp2k/bin/cp2k.psmp
    python3 cp2k2train.py s.xyz -t t.inp --cp2k-names cp2k.ssmp,cp2k.popt



Template requirements (use --check to verify)
---------------------------------------------
    &GLOBAL
      RUN_TYPE ENERGY_FORCE          ! plain ENERGY does not compute forces
    &END GLOBAL
    &FORCE_EVAL
      STRESS_TENSOR ANALYTICAL
      &PRINT
        &FORCES ON
        &END FORCES
        &STRESS_TENSOR ON
          STRESS_UNIT GPa            ! bar is also understood
        &END STRESS_TENSOR
      &END PRINT
      &SUBSYS
        &KIND <each element of the xyz> ... &END KIND


Resuming and interrupting
-------------------------
Frames whose output ends with "PROGRAM ENDED" are skipped, so simply running
the same command again resumes the calculation.  Ctrl-C (or SIGTERM) kills
every CP2K process group that this script started.  When stdout is not a
terminal the progress bar is replaced by one line every ten frames.
"""
import argparse
import glob
import math
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time

# ---- unit conversions -------------------------------------------------------
HA2EV = 27.211386245988          # hartree      -> eV
HA_BOHR2EV_A = 51.4220674763     # hartree/bohr -> eV/Angstrom
GPA_A3 = 160.2176634             # 1 GPa * 1 A^3 -> eV

# ---- defaults that can be overridden by environment variables ---------------
CP2K_ENV = os.environ.get("CP2K_ENV", "")
CP2K_DATA = os.environ.get("CP2K_DATA_DIR", "")
CP2K_BIN = os.environ.get("CP2K_BIN", "")

# names tried when looking for CP2K (--cp2k-names / $CP2K_NAMES change this)
DEFAULT_NAMES = ("cp2k.popt", "cp2k.psmp", "cp2k.ssmp", "cp2k.sopt", "cp2k",
                 "cp2k.popt.exe", "cp2k.ssmp.exe", "cp2k.exe")
CP2K_NAMES = tuple(name.strip() for name in
                   os.environ.get("CP2K_NAMES", ",".join(DEFAULT_NAMES)).split(",")
                   if name.strip())

# directories that never contain a CP2K binary and are expensive to walk
SEARCH_SKIP = {"node_modules", "__pycache__", "proc", "sys", "dev", "run", "tmp"}


# =============================================================================
# 0. Child process registry (Ctrl-C / SIGTERM cleanup)
# =============================================================================
PROCS = set()
PROCS_LOCK = threading.Lock()


def kill_all_children(signum=None, frame=None):
    """Kill every CP2K process group started by this script."""
    with PROCS_LOCK:
        procs = list(PROCS)
    for proc in procs:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), 9)
            else:
                proc.kill()
        except Exception:                                    # noqa: BLE001
            pass
    if signum is not None:
        sys.stderr.write("\ninterrupted: all CP2K jobs killed\n")
        os._exit(130)


# =============================================================================
# 1. Small helpers (kept numpy-free on purpose)
# =============================================================================
def det3(matrix):
    """Determinant of a 3x3 matrix given as three row vectors."""
    (a, b, c), (d, e, f), (g, h, i) = matrix
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def column_mean(vectors):
    """Element-wise mean of [[x, y, z], ...]."""
    n = len(vectors)
    if n == 0:
        return [0.0, 0.0, 0.0]
    return [sum(col) / n for col in zip(*vectors)]


def vector_norm(vector):
    return math.sqrt(sum(x * x for x in vector))


def natural_key(text):
    """Sort key that orders frame_2 before frame_10."""
    return [int(part) if part.isdigit() else part
            for part in re.split(r"(\d+)", text)]


# =============================================================================
# 2. Environment discovery (physical cores, CP2K, data dir, env script, MPI)
# =============================================================================
def physical_cpus():
    """Return one logical CPU id per physical core (Linux, hyperthreads excluded)."""
    cpus, current = {}, {}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("processor"):
                current["cpu"] = int(line.split(":")[1])
            elif line.startswith("physical id"):
                current["phys"] = line.split(":")[1].strip()
            elif line.startswith("core id"):
                current["core"] = line.split(":")[1].strip()
            elif not line.strip():
                if "cpu" in current:
                    cpus.setdefault((current.get("phys", "0"),
                                     current.get("core", str(current["cpu"]))),
                                    current["cpu"])
                current = {}
        if "cpu" in current:
            cpus.setdefault((current.get("phys", "0"),
                             current.get("core", str(current["cpu"]))),
                            current["cpu"])
    except OSError:
        pass
    return sorted(cpus.values()) or list(range(os.cpu_count() or 1))


def search_binary(roots, max_depth, names):
    """Bounded breadth-first search for a CP2K executable.

    Depth is counted from each root: the root itself is 0, its direct
    subdirectories are 1, and so on.  Directories at max_depth are still
    inspected for the file names but are not descended into.
    """
    for root in roots:
        root = os.path.expanduser(root)
        if not root or not os.path.isdir(root):
            continue
        base_depth = os.path.abspath(root).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(os.path.abspath(root)):
            depth = dirpath.count(os.sep) - base_depth
            dirnames[:] = [name for name in dirnames
                           if not name.startswith(".") and name not in SEARCH_SKIP]
            if depth >= max_depth:
                dirnames[:] = []
            for name in names:
                if name in filenames:
                    return os.path.join(dirpath, name)
    return ""


def find_cp2k(names=None):
    """Locate a CP2K executable: $CP2K_BIN -> PATH -> bounded search."""
    if CP2K_BIN:
        return CP2K_BIN
    names = tuple(names) if names else CP2K_NAMES
    for name in names:                        # 1) PATH
        path = shutil.which(name)
        if path:
            return path
    roots = []                                # 2) bounded directory search
    if os.environ.get("CP2K_ROOT"):
        roots.append(os.environ["CP2K_ROOT"])
    if os.environ.get("CP2K_SEARCH_PATH"):
        roots += os.environ["CP2K_SEARCH_PATH"].split(os.pathsep)
    roots += ["/opt", "/usr/local", os.path.expanduser("~")]
    try:
        depth = int(os.environ.get("CP2K_SEARCH_DEPTH", "4"))
    except ValueError:
        depth = 4
    return search_binary(roots, depth, names) or (names[0] if names else "cp2k.popt")


def find_data_dir(binary):
    """Locate a CP2K data directory (must contain BASIS_MOLOPT)."""
    candidates = [CP2K_DATA]
    if binary and os.path.sep in binary:
        bindir = os.path.dirname(os.path.abspath(binary))
        prefix = os.path.dirname(bindir)                     # .../install
        candidates += [os.path.join(prefix, "data"),
                       os.path.join(prefix, "..", "data"),
                       os.path.join(prefix, "..", "..", "data"),
                       os.path.join(prefix, "cp2k", "data")]
    candidates += ["/opt/cp2k/data", "/usr/share/cp2k/data", "/usr/local/share/cp2k/data"]
    for path in candidates:
        if path and os.path.isdir(path) and os.path.exists(os.path.join(path, "BASIS_MOLOPT")):
            return os.path.normpath(path)
    return ""


def find_env_script(binary):
    """Look for the environment script that usually ships with CP2K."""
    if CP2K_ENV and os.path.exists(CP2K_ENV):
        return CP2K_ENV
    if binary and os.path.sep in binary:
        prefix = os.path.dirname(os.path.dirname(os.path.abspath(binary)))
        for candidate in (os.path.join(prefix, "cp2k_env"),
                          os.path.join(prefix, "..", "cp2k_env"),
                          os.path.join(prefix, "..", "..", "cp2k_env"),
                          os.path.join(prefix, "setup_env.sh"),
                          os.path.join(prefix, "..", "setup_env.sh")):
            if os.path.isfile(candidate):
                return os.path.normpath(candidate)
    return ""


def find_lib_dirs(binary):
    """Shared-library directories that belong to this CP2K build."""
    dirs = []
    if binary and os.path.sep in binary:
        prefix = os.path.dirname(os.path.dirname(os.path.abspath(binary)))
        for sub in ("lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"):
            path = os.path.join(prefix, sub)
            if os.path.isdir(path):
                dirs.append(path)
    return dirs


def find_mpi():
    """Return the first available MPI launcher, or an empty string."""
    for name in ("mpirun", "mpiexec", "srun"):
        if shutil.which(name):
            return name
    return ""


# =============================================================================
# 3. Input handling (extended XYZ reader, template filler)
# =============================================================================
def read_extxyz(path, fallback_cell=None):
    """Read a multi-frame extended XYZ file.

    Returns a list of dicts with keys sym, pos, cell and kv.  Only the
    species and pos columns are used; the cell comes from Lattice="...",
    with fallback_cell (nine numbers, --cell) used for plain XYZ files.
    """
    frames = []
    with open(path) as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            n_atoms = int(line.split()[0])
            header = handle.readline()

            # header key="value" pairs, quoted ones first
            kv = dict(re.findall(r'([\w-]+)="([^"]*)"', header))
            for token in header.split():
                if "=" in token and token.split("=")[0] not in kv:
                    key, value = token.split("=", 1)
                    kv[key] = value.strip('"')

            properties = kv.get("Properties", "species:S:1:pos:R:3")
            names = properties.split(":")[0::3]
            counts = [int(x) for x in properties.split(":")[2::3]]

            symbols, positions = [], []
            for _ in range(n_atoms):
                tokens = handle.readline().split()
                fields, offset = {}, 0
                for name, count in zip(names, counts):
                    fields[name] = tokens[offset:offset + count]
                    offset += count
                symbols.append(fields["species"][0])
                positions.append([float(x) for x in fields["pos"]])

            if "Lattice" in kv:
                lattice = [float(x) for x in kv["Lattice"].split()]
            elif fallback_cell:
                lattice = list(fallback_cell)
            else:
                raise SystemExit("%s: frame %d has no Lattice= field "
                                 "(use --cell \"ax ay az bx by bz cx cy cz\")"
                                 % (path, len(frames)))

            frames.append(dict(sym=symbols, pos=positions,
                               cell=[lattice[0:3], lattice[3:6], lattice[6:9]],
                               kv=kv))
    return frames


def fill_template(template, frame, project):
    """Put one frame (cell + atoms) into a CP2K template; nothing else changes."""
    if "&COORD" not in template or "&CELL" not in template:
        raise SystemExit("the template must contain &CELL and &COORD sections")

    # 1) project name
    template = re.sub(r"(?m)^(\s*PROJECT\s+)\S+",
                      lambda match: match.group(1) + project, template, count=1)

    # 2) cell: only the A / B / C lines, keep PERIODIC and anything else
    match = re.search(r"&CELL(.*?)&END CELL", template, re.S)
    body = match.group(1)
    for tag, row in zip("ABC", frame["cell"]):
        new_line = "  %s %s" % (tag, " ".join("%.10f" % x for x in row))
        if re.search(r"(?m)^[ \t]*" + tag + r"[ \t]+\S", body):
            body = re.sub(r"(?m)^[ \t]*" + tag + r"[ \t]+.*$", new_line, body, count=1)
        else:
            body = new_line + "\n" + body
    template = template[:match.start(1)] + body + template[match.end(1):]

    # 3) coordinates
    match = re.search(r"&COORD(.*?)&END COORD", template, re.S)
    lines = "\n".join("      %-2s %14.8f %14.8f %14.8f" % (sym, pos[0], pos[1], pos[2])
                      for sym, pos in zip(frame["sym"], frame["pos"]))
    return template[:match.start(1)] + "\n" + lines + "\n    " + template[match.end(1):]


# =============================================================================
# 4. Output parsing
# =============================================================================
def parse_cell_from_output(text):
    """Read A/B/C from the CELL| Vector lines that CP2K always prints."""
    rows = []
    for tag in "abc":
        match = re.search(r"CELL\| Vector %s \[angstrom\]:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)"
                          % tag, text)
        if not match:
            return None
        rows.append([float(x) for x in match.groups()])
    return rows


def parse_coords_from_output(text):
    """Read species and positions from the ATOMIC COORDINATES block.

    The block is printed in the same atom order as the forces, which is what
    matters when the original .inp file is not available.
    """
    marker = re.search(r"ATOMIC COORDINATES IN ANGSTROM", text)
    if not marker:
        return None
    symbols, positions, started = [], [], False
    for line in text[marker.end():].splitlines():
        tokens = line.split()
        if len(tokens) >= 7 and tokens[0].isdigit():
            symbols.append(tokens[2])                 # Atom Kind Element X Y Z ...
            positions.append([float(tokens[3]), float(tokens[4]), float(tokens[5])])
            started = True
        elif started:                                 # first non-atom line ends it
            break
    return (symbols, positions) if positions else None


def parse_out(out_path, inp_path=None):
    """Parse one CP2K output file.

    Returns (record, reason).  The record holds sym, pos, cell, energy [eV],
    forces [eV/A], virial [9][eV] and converged.  The geometry is taken from
    the .inp when it exists (exact cell), otherwise from the output itself,
    so that outputs produced elsewhere can be converted too.
    """
    # tolerate the old (inp_path, out_path) argument order used by older helpers
    if inp_path and out_path.endswith(".inp") and inp_path.endswith(".out"):
        out_path, inp_path = inp_path, out_path
    try:
        text = open(out_path, errors="ignore").read()
    except OSError:
        return None, "no output file"
    if "PROGRAM ENDED" not in text:
        return None, "incomplete (PROGRAM ENDED not found)"

    # total energy
    match = re.search(r"ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+([-\d.Ee+]+)",
                      text)
    if not match:
        return None, "no total energy"
    energy = float(match.group(1)) * HA2EV

    # forces (hartree/bohr)
    force_block = re.search(r"FORCES\| Atomic forces \[hartree/bohr\](.*?)(?=\n\s*\n|\Z)",
                            text, re.S)
    if not force_block:
        return None, "no FORCES block (does the template print forces?)"
    forces = []
    for line in force_block.group(1).splitlines():
        tokens = line.replace("FORCES|", "").split()
        if len(tokens) >= 4 and tokens[0].isdigit():
            forces.append([float(x) * HA_BOHR2EV_A for x in tokens[1:4]])
    if not forces:
        return None, "empty FORCES block"

    # geometry: prefer the .inp, fall back to the output itself
    cell, symbols, positions = None, None, None
    if inp_path and os.path.exists(inp_path):
        header = open(inp_path).read()
        cell = []
        cell_block = re.search(r"&CELL(.*?)&END CELL", header, re.S).group(1)
        for tag in ("A", "B", "C"):
            match = re.search(r"^\s*" + tag + r"\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)",
                              cell_block, re.M)
            if not match:
                cell = None
                break
            cell.append([float(x) for x in match.groups()])
        coord_block = re.search(r"&COORD(.*?)&END COORD", header, re.S)
        if coord_block:
            symbols, positions = [], []
            for line in coord_block.group(1).strip().splitlines():
                tokens = line.split()
                if len(tokens) >= 4:
                    symbols.append(tokens[0])
                    positions.append([float(x) for x in tokens[1:4]])
    if cell is None:
        cell = parse_cell_from_output(text)
    if symbols is None or positions is None:
        parsed = parse_coords_from_output(text)
        if parsed is None:
            return None, "no geometry (neither .inp nor ATOMIC COORDINATES block)"
        symbols, positions = parsed
    if len(symbols) != len(forces):
        return None, "atom count and force count differ"

    # stress (GPa or bar)
    stress_block = re.search(r"STRESS\| Analytical stress tensor \[(\w+)\](.*?)(?=\n\s*\n)",
                             text, re.S)
    if not stress_block:
        return None, "no STRESS block (STRESS_TENSOR / &PRINT &STRESS_TENSOR?)"
    rows = re.findall(r"STRESS\|\s+[xyz]\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)",
                      stress_block.group(2))
    if len(rows) < 3:
        return None, "malformed stress block"
    stress = [[float(value) for value in row] for row in rows]
    if not stress_block.group(1).lower().startswith("gpa"):
        stress = [[value * 1e-4 for value in row] for row in stress]      # bar -> GPa

    volume = abs(det3(cell))
    virial = [value * volume / GPA_A3 for row in stress for value in row]  # eV

    return dict(sym=symbols, pos=positions, cell=cell, energy=energy, forces=forces,
                virial=virial, converged="SCF run converged" in text), ""


def remove_drift(forces):
    """Subtract the mean force so that sum(F) = 0 (removes CP2K's force drift)."""
    mean = column_mean(forces)
    return [[f[0] - mean[0], f[1] - mean[1], f[2] - mean[2]] for f in forces]


def write_train(path, records):
    """Write records as extended XYZ (NEP / GPUMD training format), atomically."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as handle:
        for record in records:
            lattice = " ".join("%.10f" % x for row in record["cell"] for x in row)
            virial = " ".join("%.10f" % x for x in record["virial"])
            handle.write("%d\n" % len(record["sym"]))
            handle.write('Lattice="%s" Properties=species:S:1:pos:R:3:forces:R:3 '
                         'energy=%.10f virial="%s" pbc="T T T" '
                         'config_type="%s" frame=%s\n'
                         % (lattice, record["energy"], virial,
                            record.get("config_type", ""), record.get("frame", "")))
            for sym, pos, force in zip(record["sym"], record["pos"], record["forces"]):
                handle.write("%-2s %14.8f %14.8f %14.8f %14.8f %14.8f %14.8f\n"
                             % (sym, pos[0], pos[1], pos[2], force[0], force[1], force[2]))
    os.replace(tmp_path, path)          # never leave a half-written train.xyz
    return len(records)


# =============================================================================
# 5. Progress reporting
# =============================================================================
def format_duration(seconds):
    seconds = int(max(seconds, 0))
    if seconds >= 3600:
        return "%dh%02dm" % (seconds // 3600, (seconds % 3600) // 60)
    return "%dm%02ds" % (seconds // 60, seconds % 60)


class Progress:
    """Single-line progress bar; falls back to one line per ten frames in a log."""

    def __init__(self, total):
        self.total = total
        self.done = 0
        self.ok = self.fail = self.noconv = 0
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.running = {}

    def start(self, name):
        with self.lock:
            self.running[name] = time.time()
        self._draw()

    def finish(self, name, ok, converged):
        with self.lock:
            self.running.pop(name, None)
            self.done += 1
            self.ok += 1 if ok else 0
            self.fail += 0 if ok else 1
            self.noconv += 0 if (not ok or converged) else 1
        self._draw()

    def _draw(self, final=False):
        with self.lock:
            fraction = self.done / max(self.total, 1)
            elapsed = time.time() - self.t0
            rate = elapsed / max(self.done, 1)
            eta = (self.total - self.done) * rate
            if not sys.stdout.isatty():
                if final or self.done % 10 == 0:
                    sys.stdout.write("[%5.1f%%] %d/%d  elapsed %s  ETA %s  "
                                     "ok %d fail %d noconv %d\n"
                                     % (100 * fraction, self.done, self.total,
                                        format_duration(elapsed), format_duration(eta),
                                        self.ok, self.fail, self.noconv))
                    sys.stdout.flush()
                return
            bar = int(fraction * 28)
            running = ",".join(name.replace("frame_", "").replace(".inp", "")
                               for name in list(self.running)[:3])
            line = ("\r[%s%s] %5.1f%% %d/%d  %s  ETA %s  ok %d fail %d noconv %d  run: %s"
                    % ("#" * bar, "-" * (28 - bar), 100 * fraction, self.done, self.total,
                       format_duration(elapsed), format_duration(eta),
                       self.ok, self.fail, self.noconv, running))
            sys.stdout.write(line + " " * 8)
            sys.stdout.flush()
            if final:
                sys.stdout.write("\n")
                sys.stdout.flush()


# =============================================================================
# 6. Running CP2K
# =============================================================================
# MPI launchers with --bind-to core recompute the binding from the whole machine
# and silently ignore a taskset mask (Open MPI 5 does exactly that: ranks land
# on (0,96), (1,97), ...).  Two jobs would then share the same cores.  So the
# job is pinned with taskset, MPI binding is disabled, and every rank pins
# itself to one CPU of its own job's mask through this tiny launcher.
PINNER_SCRIPT = """#!/bin/bash
# pin one MPI rank to one CPU taken from $PIN_CPUS (set per job by cp2k2train.py)
IFS=, read -ra __cpus <<< "${PIN_CPUS:-}"
r=${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-${PMI_RANK:-0}}}
if [ ${#__cpus[@]} -gt 0 ] && [ -n "${__cpus[$r]}" ]; then
  exec taskset -c "${__cpus[$r]}" "$@"
fi
exec "$@"
"""

def build_argv(slot, inp_name, args):
    """Command line (argv list, no shell) for one frame."""
    argv = []

    # pin job 'slot' to its own slice of physical cores
    if not getattr(args, "no_taskset", False) and getattr(args, "cpu_list", None):
        cpus = args.cpu_list[slot * args.cores:(slot + 1) * args.cores]
        if cpus:
            if cpus == list(range(cpus[0], cpus[0] + len(cpus))):
                argv += ["taskset", "-c", "%d-%d" % (cpus[0], cpus[-1])]
            else:
                argv += ["taskset", "-c", ",".join(str(cpu) for cpu in cpus)]

    # MPI launcher (omitted in serial mode)
    if getattr(args, "mpi", "") and not getattr(args, "serial", False):
        argv += args.mpi.split() + ["-np", str(args.cores)]
        if getattr(args, "pinner", ""):
            # taskset already confines the job; stop MPI from re-binding
            # outside that mask and let every rank pin itself
            argv += ["--bind-to", "none", args.pinner]
        elif getattr(args, "bind", ""):
            argv += ["--bind-to", args.bind]

    argv += [args.cp2k_bin, inp_name]
    return argv


def is_done(out_path):
    """True when CP2K finished normally."""
    return os.path.exists(out_path) and \
        "PROGRAM ENDED" in open(out_path, errors="ignore").read()


def run_one(slot, inp_name, args):
    """Run one frame; return (finished, scf_converged)."""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(args.cores) if getattr(args, "serial", False) else "1"
    if getattr(args, "cpu_list", None):
        cpus = args.cpu_list[slot * args.cores:(slot + 1) * args.cores]
        env["PIN_CPUS"] = ",".join(str(cpu) for cpu in cpus)
    if args.data_dir:
        env["CP2K_DATA_DIR"] = args.data_dir
    lib_dirs = find_lib_dirs(args.cp2k_bin)
    if lib_dirs:
        key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        env[key] = ":".join(lib_dirs + ([env[key]] if env.get(key) else []))

    argv = build_argv(slot, inp_name, args)
    if getattr(args, "cp2k_env", "") and os.path.exists(args.cp2k_env):
        inner = " ".join(shlex.quote(part) for part in argv)
        argv = ["bash", "-c", "source %s && exec %s"
                % (shlex.quote(args.cp2k_env), inner)]

    out_path = os.path.join(args.workdir, inp_name + ".out")
    started = time.time()
    with open(out_path, "w") as handle:
        proc = subprocess.Popen(argv, cwd=args.workdir, env=env, stdout=handle,
                                stderr=subprocess.STDOUT,
                                start_new_session=(os.name == "posix"))
        with PROCS_LOCK:
            PROCS.add(proc)
        try:
            if getattr(args, "timeout", 0):
                proc.wait(timeout=args.timeout)
            else:
                proc.wait()
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(proc.pid), 9)
                else:
                    proc.kill()
            except Exception:                                # noqa: BLE001
                pass
            proc.wait()
            sys.stderr.write("\n[timeout] %s exceeded %d s and was killed\n"
                             % (inp_name, args.timeout))
        finally:
            with PROCS_LOCK:
                PROCS.discard(proc)

    finished = is_done(out_path)
    converged = finished and "SCF run converged" in open(out_path, errors="ignore").read()

    # CP2K writes one localLog per MPI rank: always drop them
    clean_locallogs(args.workdir)

    # drop the wavefunction restart file to keep the directory small
    if getattr(args, "clean_wfn", False) and finished:
        for leftover in glob.glob(os.path.join(args.workdir, "*-RESTART.wfn")):
            try:
                os.remove(leftover)
            except OSError:
                pass

    if not finished:
        text = open(out_path, errors="ignore").read()
        for line in text.splitlines():
            if re.search(r"ABORT|error while loading|not found|No such file|"
                         r"unknown subsection|unknown keyword|illegal", line, re.I):
                sys.stderr.write("\n[fail] %s: %s\n" % (inp_name, line.strip()[:200]))
                break

    append_log(args, "%s finished=%s converged=%s %.0fs"
               % (inp_name, finished, converged, time.time() - started))
    return finished, converged


def append_log(args, message):
    """Append one line to <workdir>/cp2k2train.log."""
    path = os.path.join(args.workdir, "cp2k2train.log")
    try:
        with open(path, "a") as handle:
            handle.write("%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), message))
    except OSError:
        pass


def run_queue(todo, args, prog):
    """Consume the queue with args.ntasks workers, each on its own core slice."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = queue.Queue()
    for item in todo:
        jobs.put(item)

    def worker(slot):
        while True:
            try:
                inp_path = jobs.get_nowait()
            except queue.Empty:
                return
            name = os.path.basename(inp_path)
            prog.start(name)
            attempts = 1 + max(getattr(args, "retry", 0), 0)
            ok = converged = False
            for attempt in range(attempts):
                try:
                    ok, converged = run_one(slot, name, args)
                except Exception as exc:                     # noqa: BLE001
                    sys.stderr.write("\n[fail] %s: %s\n" % (name, exc))
                    ok, converged = False, False
                if ok:
                    break
                if attempt + 1 < attempts:
                    sys.stderr.write("\n[retry] %s (%d/%d)\n"
                                     % (name, attempt + 1, attempts - 1))
            prog.finish(name, ok, converged)

    with ThreadPoolExecutor(max_workers=args.ntasks) as pool:
        for slot in range(args.ntasks):
            pool.submit(worker, slot)


# backwards-compatible alias (older helper scripts use this name)
run_parallel = run_queue


# =============================================================================
# 7. Building train.xyz
# =============================================================================
def is_locallog(name):
    """CP2K writes one <frame>_localLog_p<rank>.out per MPI rank; not data."""
    return "localLog" in name or name.endswith(".localLog")


def clean_locallogs(workdir):
    """Delete CP2K per-rank local log files; returns how many were removed."""
    removed = 0
    for path in glob.glob(os.path.join(workdir, "*localLog*")):
        if os.path.isfile(path):
            try:
                os.remove(path)
                removed += 1
            except OSError:
                pass
    return removed


def find_outputs(workdir):
    """All real CP2K outputs in a directory, in natural order (no local logs)."""
    paths = [path for path in glob.glob(os.path.join(workdir, "*.out"))
             if not is_locallog(os.path.basename(path))]
    return sorted(paths, key=lambda path: natural_key(os.path.basename(path)))


def frame_index(path, fallback):
    """Frame number taken from the file name, or a running index if absent."""
    match = re.search(r"(\d+)", os.path.basename(path))
    return int(match.group(1)) if match else fallback


def build_train(args):
    """Parse every output in args.workdir and write args.out.

    Returns (written, unconverged, parse_errors).
    """
    records, errors, n_unconverged = [], {}, 0
    for index, out_path in enumerate(find_outputs(args.workdir)):
        inp_path = out_path[:-4] if out_path.endswith(".out") else out_path + ".inp"
        record, reason = parse_out(out_path, inp_path)
        if record is None:
            errors[reason] = errors.get(reason, 0) + 1
            continue
        if not record["converged"] and not args.all:
            n_unconverged += 1
            continue
        if getattr(args, "zero_net_force", True):
            record["forces"] = remove_drift(record["forces"])
        record["config_type"] = "cp2k2xyz"
        record["frame"] = frame_index(out_path, index)
        records.append(record)
    written = write_train(args.out_path, records) if records else 0
    return written, n_unconverged, errors


def reporter(prog, args, stop):
    """Background thread: rewrite train.xyz every --update-every frames."""
    last = 0
    while not stop.wait(2.0):
        with prog.lock:
            done = prog.done
        if done - last >= args.update_every:
            last = done
            written, _, _ = build_train(args)
            sys.stdout.write("\n[update] %s <- %d frames (%d/%d finished)\n"
                             % (args.out_path, written, done, prog.total))
            sys.stdout.flush()
            prog._draw()


def resolve_out_path(args):
    """Where train.xyz goes: next to the input xyz unless --out says otherwise."""
    if os.path.isabs(args.out) or os.path.dirname(args.out):
        return args.out                       # explicit path, use as given
    if args.xyz:
        return os.path.join(os.path.dirname(os.path.abspath(args.xyz)), args.out)
    return os.path.join(args.workdir, args.out)


def summarise(records_path, n_written):
    """Print a short summary of the training file that was just written."""
    if not n_written:
        return
    total_atoms = 0
    energy_sum = 0.0
    max_force = 0.0
    with open(records_path) as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            n_atoms = int(line.split()[0])
            header = handle.readline()
            match = re.search(r"energy=([-\d.]+)", header)
            if match:
                energy_sum += float(match.group(1))
            total_atoms += n_atoms
            for _ in range(n_atoms):
                tokens = handle.readline().split()
                force = [float(x) for x in tokens[4:7]]
                max_force = max(max_force, vector_norm(force))
    print("summary    : %d frames, %d atoms, mean E/atom = %.4f eV, max|F| = %.3f eV/A"
          % (n_written, total_atoms, energy_sum / max(total_atoms, 1), max_force))


# =============================================================================
# 8. Template check
# =============================================================================
def check_template(template, frames):
    """Verify that a template provides everything the parser needs."""
    print("template check")
    failures = []

    def report(ok, message, fatal=True):
        print("  [%s] %s" % ("ok  " if ok else ("FAIL" if fatal else "warn"), message))
        if not ok and fatal:
            failures.append(message)

    report("&CELL" in template and "&COORD" in template,
           "&CELL and &COORD present")
    report(bool(re.search(r"RUN_TYPE\s+ENERGY_FORCE", template)),
           "RUN_TYPE ENERGY_FORCE (plain ENERGY computes no forces)")
    report("STRESS_TENSOR" in template, "STRESS_TENSOR (required for the virial)")
    report("&FORCES ON" in template, "&PRINT &FORCES ON (required for forces)")
    report("&STRESS_TENSOR ON" in template,
           "&PRINT &STRESS_TENSOR ON (required for the virial)", fatal=False)

    kinds = set(re.findall(r"&KIND\s+([A-Za-z]+)", template))
    if frames:
        elements = set(sym for frame in frames for sym in frame["sym"])
        missing = elements - kinds
        if missing:
            report(False, "no &KIND for: %s (template has: %s)"
                   % (", ".join(sorted(missing)), ", ".join(sorted(kinds)) or "none"))
        else:
            report(True, "all elements have a &KIND (%s)" % ", ".join(sorted(elements)))
        print("  species: %s   frames: %d   atoms/frame: %d..%d"
              % (", ".join(sorted(elements)), len(frames),
                 min(len(frame["sym"]) for frame in frames),
                 max(len(frame["sym"]) for frame in frames)))

    print("  result: %s" % ("ready to run" if not failures else "fix the FAIL items first"))
    return 0 if not failures else 1


# =============================================================================
# 9. Command line
# =============================================================================
def build_parser():
    parser = argparse.ArgumentParser(
        description="Batch structures -> CP2K single points -> train.xyz (NEP/GPUMD)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    # input / output
    parser.add_argument("xyz", nargs="?", default="",
                        help="input extended XYZ (many frames); optional with --convert-only")
    parser.add_argument("-t", "--template", default="", help="CP2K input template")
    parser.add_argument("--workdir", default="",
                        help="directory for .inp/.out (default: <xyz name>_cp2k)")
    parser.add_argument("--out", default="train.xyz", help="output training file")

    # run control
    parser.add_argument("--ntasks", type=int, default=0,
                        help="parallel CP2K jobs (default 1 job with all physical cores)")
    parser.add_argument("--cores", type=int, default=0,
                        help="MPI ranks per job (default physical cores / jobs)")
    parser.add_argument("--timeout", type=int, default=0,
                        help="kill a frame after this many seconds (0 = no limit)")
    parser.add_argument("--retry", type=int, default=0,
                        help="retry a failed frame this many times")
    parser.add_argument("--no-run", action="store_true", help="only write the .inp files")
    parser.add_argument("--convert-only", action="store_true",
                        help="only parse existing .out files, run nothing")
    parser.add_argument("--dry-run", action="store_true",
                        help="write the .inp files and print the commands")
    parser.add_argument("--check", action="store_true", help="only check the template")
    parser.add_argument("--limit", type=int, default=0, help="only process the first N frames")

    # data options
    parser.add_argument("--cell", default="",
                        help="fallback cell for plain XYZ (9 numbers)")
    parser.add_argument("--all", action="store_true", help="keep non-converged frames")
    parser.add_argument("--keep-net-force", action="store_true",
                        help="do not remove the mean force (default: remove it)")
    parser.add_argument("--order", choices=["cost", "index"], default="cost",
                        help="queue order: cheapest first (default) or by frame number")
    parser.add_argument("--update-every", type=int, default=100,
                        help="rewrite train.xyz every N finished frames")
    parser.add_argument("--eps-scf", default="", help="override EPS_SCF in the template")
    parser.add_argument("--max-scf", default="", help="override MAX_SCF in the template")
    parser.add_argument("--keep-wfn", action="store_true",
                        help="keep *-RESTART.wfn (removed by default to save space)")

    # CP2K discovery
    parser.add_argument("--cp2k-bin", default=CP2K_BIN,
                        help="CP2K executable (default: auto-detect)")
    parser.add_argument("--cp2k-names", default="",
                        help="comma separated name order for auto-detection (default %s)"
                             % ",".join(CP2K_NAMES))
    parser.add_argument("--cp2k-env", default=CP2K_ENV,
                        help="shell script to source first (default: auto-detect)")
    parser.add_argument("--data-dir", default=CP2K_DATA,
                        help="CP2K_DATA_DIR (default: auto-detect)")
    parser.add_argument("--mpi", default="", help="MPI launcher (default: auto-detect)")
    parser.add_argument("--serial", action="store_true",
                        help="no MPI: one process with OpenMP threads")
    parser.add_argument("--bind", default="core",
                        help="--bind-to value, used only when taskset pinning "
                             "is unavailable (with taskset the jobs use "
                             "--bind-to none plus per-rank pinning)")
    parser.add_argument("--no-bind", action="store_true", help="do not pass --bind-to")
    parser.add_argument("--allow-oversubscribe", action="store_true",
                        help="keep an explicit --cores even if jobs then share cores")
    parser.add_argument("--no-taskset", action="store_true",
                        help="do not pin jobs (automatic on non-Linux)")
    return parser


# =============================================================================
# 10. Main
# =============================================================================
def resolve_environment(args):
    """Detect and print CP2K, data directory, MPI and the level of parallelism."""
    names = tuple(name.strip() for name in args.cp2k_names.split(",") if name.strip()) \
        or CP2K_NAMES
    explicit_binary = bool(args.cp2k_bin)
    args.cp2k_bin = args.cp2k_bin or find_cp2k(names)
    args.cp2k_env = args.cp2k_env or find_env_script(args.cp2k_bin)
    args.data_dir = args.data_dir or find_data_dir(args.cp2k_bin)
    args.cpu_list = physical_cpus()
    n_physical = len(args.cpu_list)

    # ssmp / sopt are not MPI builds: run one process with OpenMP threads
    base = os.path.basename(args.cp2k_bin).lower()
    serial_hint = ("ssmp" in base or "sopt" in base) and not args.serial
    if serial_hint:
        args.serial = True
    if not args.mpi and not args.serial:
        args.mpi = find_mpi()
        if not args.mpi:
            args.serial = True

    if args.ntasks <= 0:
        args.ntasks = 1                      # default: one job, all physical cores
    if args.cores <= 0:
        args.cores = max(1, n_physical // args.ntasks)
    elif args.ntasks * args.cores > n_physical and not args.allow_oversubscribe:
        # never let two jobs land on the same physical core
        reduced = max(1, n_physical // args.ntasks)
        print("[warn] --cores %d x %d jobs needs %d cores but only %d physical "
              "cores exist; reduced to %d ranks per job so the jobs stay disjoint"
              % (args.cores, args.ntasks, args.ntasks * args.cores,
                 n_physical, reduced))
        args.cores = reduced
    if args.ntasks * args.cores > len(args.cpu_list):
        # only reachable with --allow-oversubscribe: repeat the CPU list so
        # every job still gets a (possibly shared) pinning mask
        need = args.ntasks * args.cores
        repeat = need // max(len(args.cpu_list), 1) + 1
        args.cpu_list = (args.cpu_list * repeat)[:need]
    if not shutil.which("taskset"):
        args.no_taskset = True
    n_ranks = args.ntasks * args.cores

    if not explicit_binary:
        print("lookup     : %s" % " -> ".join(names))
    found = os.path.exists(args.cp2k_bin) or shutil.which(args.cp2k_bin)
    print("cp2k       : %s%s" % (args.cp2k_bin,
                                 "" if found else "  [not found: use --cp2k-bin]"))
    print("data dir   : %s" % (args.data_dir or "[not found: use --data-dir]"))
    print("env script : %s" % (args.cp2k_env or "[none]"))
    print("launcher   : %s" % ("serial, OMP=%d" % args.cores if args.serial
                               else "%s -np %d" % (args.mpi, args.cores)))
    print("topology   : %d physical cores -> %d job%s x %d ranks = %d ranks"
          % (n_physical, args.ntasks, "" if args.ntasks == 1 else "s",
             args.cores, n_ranks))
    if args.no_taskset:
        print("pinning    : none (jobs can share cores; install util-linux "
              "for taskset or drop --no-taskset)")
    else:
        ranges = []
        for slot in range(args.ntasks):
            cpus = args.cpu_list[slot * args.cores:(slot + 1) * args.cores]
            if len(cpus) != args.cores:      # cannot happen after the clamp above
                raise SystemExit("internal error: job %d only has %d of %d cores"
                                 % (slot, len(cpus), args.cores))
            if cpus == list(range(cpus[0], cpus[0] + len(cpus))):
                ranges.append("%d-%d" % (cpus[0], cpus[-1]))
            else:
                ranges.append(",".join(str(cpu) for cpu in cpus))
        shown = ranges if len(ranges) <= 8 else ranges[:8] + ["..."]
        if n_ranks > n_physical:
            print("pinning    : %s (OVERSUBSCRIBED: %d ranks on %d physical cores, "
                  "jobs share cores)" % (" | ".join(shown), n_ranks, n_physical))
        else:
            print("pinning    : %s (disjoint, %d physical cores each, no sharing)"
                  % (" | ".join(shown), args.cores))
    if serial_hint:
        print("[note] %s is not an MPI build -> one process with %d OMP threads"
              % (os.path.basename(args.cp2k_bin), args.cores))
    if n_ranks > n_physical:
        print("[warn] %d ranks on %d physical cores: oversubscribed, "
              "lower --ntasks/--cores if it is slow" % (n_ranks, n_physical))
    print("net force  : %s" % ("removed (sum(F)=0)" if args.zero_net_force
                               else "kept as printed by CP2K"))


def prepare_inputs(args, template, frames):
    """Write one .inp per frame (existing files are kept, so runs can resume)."""
    os.makedirs(args.workdir, exist_ok=True)
    for index, frame in enumerate(frames):
        path = os.path.join(args.workdir, "frame_%04d.inp" % index)
        if not os.path.exists(path):
            open(path, "w").write(fill_template(template, frame, "frame_%04d" % index))
    print("inputs     : %s/frame_*.inp (%d frame%s)" % (args.workdir, len(frames), "" if len(frames)==1 else "s"))


def queue_order(todo, args):
    """Cheapest frames first (atoms x cell volume), or keep the input order."""
    if args.order == "index":
        return todo

    def cost(path):
        text = open(path).read()
        block = re.search(r"&COORD(.*?)&END COORD", text, re.S)
        n_atoms = len([line for line in block.group(1).strip().splitlines()
                       if len(line.split()) >= 4])
        cell_text = re.search(r"&CELL(.*?)&END CELL", text, re.S).group(1)
        rows = []
        for tag in ("A", "B", "C"):
            match = re.search(r"^\s*" + tag + r"\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)",
                              cell_text, re.M)
            rows.append([float(x) for x in match.groups()])
        return n_atoms * abs(det3(rows))

    return sorted(todo, key=cost)


def main():
    args = build_parser().parse_args()
    args.zero_net_force = not args.keep_net_force
    args.clean_wfn = not args.keep_wfn
    if args.no_bind:
        args.bind = ""
    if args.cell:
        args.cell = [float(x) for x in args.cell.split()]
        if len(args.cell) != 9:
            raise SystemExit("--cell needs 9 numbers")
    if not args.template and not args.convert_only:
        candidates = sorted(path for path in glob.glob("*.inp")
                            if not os.path.basename(path).startswith("frame_"))
        if len(candidates) == 1:
            args.template = candidates[0]
            print("template   : %s (auto-detected, the only .inp here)" % args.template)
        elif not candidates:
            raise SystemExit("missing template: use -t template.inp")
        else:
            raise SystemExit("several .inp files here, pick one with -t:\n  "
                             + "\n  ".join(candidates))

    # ---- template ----
    template = open(args.template).read() if args.template else ""
    if args.eps_scf:
        template, count = re.subn(r"EPS_SCF\s+\S+", "EPS_SCF " + args.eps_scf, template)
        print("EPS_SCF    : -> %s (%d replacement)" % (args.eps_scf, count))
    if args.max_scf:
        template, count = re.subn(r"MAX_SCF\s+\d+", "MAX_SCF " + args.max_scf, template)
        print("MAX_SCF    : -> %s (%d replacement)" % (args.max_scf, count))

    # ---- structures ----
    frames = []
    if args.xyz:
        frames = read_extxyz(args.xyz, fallback_cell=args.cell)
        if args.limit > 0:
            frames = frames[:args.limit]
        print("read       : %s (%d frame%s%s)"
              % (args.xyz, len(frames), "" if len(frames) == 1 else "s",
                 ", truncated by --limit" if args.limit else ""))
    elif not args.convert_only:
        raise SystemExit("missing structures: give an extended XYZ file")

    if args.check:
        if not template:
            raise SystemExit("--check needs -t template.inp")
        sys.exit(check_template(template, frames))

    # ---- work directory ----
    if not args.workdir:
        if args.xyz:
            args.workdir = os.path.splitext(os.path.basename(args.xyz))[0] + "_cp2k"
        else:
            raise SystemExit("--convert-only without an input file needs --workdir")
    os.makedirs(args.workdir, exist_ok=True)
    args.out_path = resolve_out_path(args)
    args.pinner = ""
    if not args.no_taskset and shutil.which("taskset"):
        pinner_path = os.path.join(os.path.abspath(args.workdir), "pin_rank.sh")
        with open(pinner_path, "w") as handle:
            handle.write(PINNER_SCRIPT)
        os.chmod(pinner_path, 0o755)
        args.pinner = pinner_path
    stale = clean_locallogs(args.workdir)
    if stale:
        print("cleanup    : removed %d stale localLog files" % stale)
    append_log(args, "=== run started: %s" % " ".join(sys.argv[1:]))

    # ---- environment ----
    resolve_environment(args)

    # ---- inputs ----
    if frames and not args.convert_only:
        kinds = set(re.findall(r"&KIND\s+([A-Za-z]+)", template))
        elements = set(sym for frame in frames for sym in frame["sym"])
        if kinds and (elements - kinds):
            print("[warn] template has no &KIND for: %s" % ", ".join(sorted(elements - kinds)))
        prepare_inputs(args, template, frames)

    if args.dry_run:
        for index in range(min(2, len(frames))):
            name = "frame_%04d.inp" % index
            print("  cmd[%d]   : %s" % (index, " ".join(build_argv(index, name, args))))
        print("dry run    : nothing was executed")
        return

    # ---- calculation ----
    if frames and not args.no_run and not args.convert_only:
        todo = [os.path.join(args.workdir, "frame_%04d.inp" % index)
                for index in range(len(frames))]
        todo = [path for path in todo if not is_done(path + ".out")]
        print("to run     : %d frames" % len(todo))
        if todo:
            todo = queue_order(todo, args)
            prog = Progress(len(todo))
            prog._draw()
            stop = threading.Event()
            thread = threading.Thread(target=reporter, args=(prog, args, stop), daemon=True)
            thread.start()
            try:
                run_queue(todo, args, prog)
            finally:
                stop.set()
                thread.join(timeout=5)
            prog._draw(final=True)
            print("finished   : ok %d, failed %d, non-converged %d, %.1f min"
                  % (prog.ok, prog.fail, prog.noconv, (time.time() - prog.t0) / 60))

    # ---- training file ----
    clean_locallogs(args.workdir)
    written, n_unconverged, errors = build_train(args)
    target = args.out_path
    if written:
        print("train.xyz  : %s (%d frames%s)"
              % (target, written,
                 "" if not n_unconverged else ", %d unconverged skipped" % n_unconverged))
        summarise(target, written)
    else:
        print("train.xyz  : nothing to convert")
    if errors:
        print("unparsed   : %s" % errors)
    append_log(args, "=== run finished: %d frames written" % written)


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGINT, kill_all_children)
    try:
        signal.signal(signal.SIGTERM, kill_all_children)
    except (AttributeError, ValueError):
        pass
    main()
