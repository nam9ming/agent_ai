from pathlib import Path
import subprocess
import os

class PreprocessingAgent:
    def __init__(self, defects4j_home: Path, repos_root: Path, collect_methods_dir: Path | None = None):
        self.defects4j_home = defects4j_home.resolve()
        self.repos_root = repos_root.resolve()
        if collect_methods_dir:
            self.collect_methods_dir = collect_methods_dir.resolve()
        else:
            # repos_root is expected to be .../Collect_Methods/repos, so parent is Collect_Methods
            self.collect_methods_dir = self.repos_root.parent.resolve()
        os.environ["D4J_HOME"] = str(self.defects4j_home)
        # Optional: prepend defects4j bin to PATH so subprocesses can find it without full path
        d4j_bin = self.defects4j_home / "framework" / "bin"
        os.environ["PATH"] = f"{d4j_bin}:{os.environ.get('PATH','')}"
    
    def run(self, bug: str):
        project, bug_num = bug.split('-')
        # 1. Checkout buggy/fixed
        self.checkout_versions(project, bug_num)

        # 2. Collect file lists (written where the extractor expects: sibling of Collect_Methods)
        buggy_list = self.collect_file_list(bug, version="buggy")
        fixed_list = self.collect_file_list(bug, version="fixed")

        # 3. Extract methods via Collect_Methods
        self.extract_methods(bug)

        return {
            "buggy_file_list": str(buggy_list),
            "fixed_file_list": str(fixed_list)
        }

    def checkout_versions(self, project: str, bug_num: str):
        for suffix, label in (("b", "buggy"), ("f", "fixed")):
            version_flag = f"{bug_num}{suffix}"
            checkout_dir = self.repos_root / f"{project}-{bug_num}_{label}"
            if checkout_dir.exists():
                print(f"[skip] {label} already checked out at {checkout_dir}")
            else:
                checkout_dir.mkdir(parents=True, exist_ok=True)
                print(f"[checkout] {project}-{version_flag} into {checkout_dir}")
                subprocess.run([
                    str(self.defects4j_home / "framework" / "bin" / "defects4j"),
                    "checkout",
                    "-p", project,
                    "-v", version_flag,
                    "-w", str(checkout_dir)
                ], check=True)

    def d4j_path_prefix(self, proj: str, bug_num: int) -> str:
        if proj == 'Chart':
            return 'source/'
        elif proj == 'Closure':
            return 'src/'
        elif proj == 'Lang':
            return 'src/main/java/' if bug_num <= 35 else 'src/java/'
        elif proj == 'Math':
            return 'src/main/java/' if bug_num <= 84 else 'src/java/'
        elif proj == 'Mockito':
            return 'src/'
        elif proj == 'Time':
            return 'src/main/java/'
        elif proj == 'Cli':
            return 'src/java/' if bug_num <= 29 else 'src/main/java/'
        elif proj == 'Codec':
            return 'src/java/' if bug_num <= 10 else 'src/main/java/'
        elif proj == 'Collections':
            return 'src/main/java/'
        elif proj == 'Compress':
            return 'src/main/java/'
        elif proj == 'Csv':
            return 'src/main/java/'
        elif proj == 'Gson':
            return 'gson/src/main/java/'
        elif proj in ('JacksonCore', 'JacksonDatabind', 'JacksonXml'):
            return 'src/main/java/'
        elif proj == 'Jsoup':
            return 'src/main/java/'
        elif proj == 'JxPath':
            return 'src/java/'
        else:
            raise ValueError(f'Unrecognized project {proj}')

    def collect_file_list(self, bug: str, version: str):
        project, bug_num = bug.split('-')
        version_label = f"{project}-{bug_num}_{version}"
        repo_dir = self.repos_root / version_label
        prefix = self.d4j_path_prefix(project, int(bug_num))
        search_root = repo_dir / prefix

        # Put file lists where the original extractor expects: sibling to Collect_Methods.
        out_dir = self.collect_methods_dir.parent / f"file_lists_{version}"
        out_dir.mkdir(parents=True, exist_ok=True)
        list_path = out_dir / f"{bug}.txt"
        file_list = []

        if not search_root.exists():
            print(f"[warning] expected source path does not exist: {search_root}")
        else:
            for root, _, files in os.walk(search_root):
                for file in files:
                    if not file.endswith('.java'):
                        continue
                    full_path = Path(root) / file
                    file_list.append(str(full_path))

        with open(list_path, 'w') as f:
            for p in file_list:
                f.write(p + "\n")
        print(f"[collected] {version} file list for {bug}: {list_path} ({len(file_list)} entries)")
        return list_path

    def extract_methods(self, bug: str):
        cm_dir = self.collect_methods_dir
        if not cm_dir.exists():
            raise RuntimeError(f"Collect_Methods directory not found at {cm_dir}")
        # Write bug_list.txt (single line)
        bug_list_path = cm_dir / "bug_list.txt"
        with open(bug_list_path, "w") as f:
            f.write(bug + "\n")

        # Build extractor
        print("[method extraction] mvn clean install")
        subprocess.run(["mvn", "clean", "install"], cwd=str(cm_dir), check=True)

        # Run extraction
        print(f"[method extraction] running extractor for {bug}")
        try:
            subprocess.run(["bash", "run.sh"], cwd=str(cm_dir), check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Method extraction script failed: {e}") from e
