# Publishing The Clean Project

This repository is already prepared for GitHub publishing.

Prepared locally:

- clean core code layout
- bundled formal four-PDE DF-SSGNO results
- local git history on branch `main`

The only missing step is the actual GitHub remote target and authentication.

## Local repository state

- branch: `main`
- commits:
  - `3f62b8e` Initial clean DF-SSGNO core release
  - `d67c754` Add bundled formal four-PDE results

## Push commands

After creating an empty GitHub repository, run:

```bash
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

If `origin` already exists, run:

```bash
git remote set-url origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

## Bundled result paths

- `reports/formal_four_pdes/dfssgno/`
- `reports/formal_four_pdes/comparison.md`
- `reports/formal_four_pdes/comparison.json`
- `runs/formal_four_pdes/dfssgno/`