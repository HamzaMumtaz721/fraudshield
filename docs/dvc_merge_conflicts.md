# Handling merge conflicts with DVC-tracked data

FraudShield keeps data out of Git. Git stores only small pointer files
(`data/raw/paysim.csv.dvc`, `data/sample/paysim_sample.csv.dvc`), and the data
itself lives in DVC remotes (`localstore` at `D:\fordvc`, and `dagshub` at
`https://dagshub.com/HamzaMumtaz721/fraudshield.dvc`). A merge conflict on data
therefore shows up as a conflict in a `.dvc` file (or in `dvc.lock`), not in the
CSV.

## Why a conflict happens

Two branches change the same dataset. Each runs `dvc add`, so each `.dvc` file
records a different `md5`. When the second branch is merged, Git sees two edits
to the same line:

```text
outs:
<<<<<<< HEAD
- md5: 3f1c...a9
  size: 412318
=======
- md5: 8b27...e0
  size: 398102
>>>>>>> feature/clean-amounts
  path: paysim_sample.csv
```

Git cannot merge the data itself; it only sees the two hashes. Someone has to
decide which data is correct.

## How we resolve it

1. **Fetch both versions** so the decision is based on the real data:
   ```bash
   git fetch origin
   dvc pull -r localstore
   ```
2. **Decide**, based on what each branch did to the data:
   - **Keep one version.** Take one side of the `.dvc` file, then restore the
     matching data:
     ```bash
     git checkout --theirs data/sample/paysim_sample.csv.dvc   # or --ours
     dvc checkout data/sample/paysim_sample.csv.dvc
     ```
   - **Combine both changes** (for example, one branch added rows and the other
     fixed a column). Check out each version's data, combine it with a script,
     and track the result as a new version:
     ```bash
     dvc add data/sample/paysim_sample.csv
     ```
3. **Pipeline lock file.** If `dvc.lock` conflicts, do not edit the hashes by hand.
   Accept either side, then run `dvc repro` so the lock file is regenerated from
   the actual outputs.
4. **Validate before finishing the merge.** Run the data checks and tests so the
   merged data passes the same gates as any other change:
   ```bash
   python -m src.data.prepare --check-only
   pytest -q
   ```
5. **Finish and publish:**
   ```bash
   git add data/sample/paysim_sample.csv.dvc dvc.lock
   git commit -m "Resolve data conflict in paysim_sample"
   dvc push -r localstore
   dvc push -r dagshub data/sample/paysim_sample.csv.dvc
   git push
   ```
   Pushing the data before (or together with) the Git commit matters: a pointer
   on GitHub whose data is not in a remote breaks `dvc pull` for everyone else.

## Directory outputs: the DVC merge driver

For a tracked *directory* where branches only add files, DVC can merge
automatically. Enable it once per clone:

```bash
git config merge.dvc.name "DVC merge driver"
git config merge.dvc.driver "dvc git-hook merge-driver --ancestor %O --our %A --their %B"
echo "*.dvc merge=dvc" >> .gitattributes
```

It does not help for a single file such as a CSV: a file has one hash, so a
person still has to choose or combine as described above.

## How we avoid conflicts

- One owner per dataset at a time; data changes go in their own small PR.
- Every data change includes its `.dvc` file and a `dvc push`, so the pointer on
  `main` always has data behind it.
- Reviewers check the `.dvc` diff (`md5`, `size`) together with the code change
  that produced it.
- After merging, everyone runs `git pull` then `dvc pull` to stay in sync.
