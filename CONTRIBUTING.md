# Contributing

## Everyday work

1. Branch from `main`, for example `rl-racer/new-reward` or `neoracer/faster-corners`.
2. Keep each PR to one project, and small enough to review in one sitting.
3. Get one approval, then merge.

Experiments can stay on a branch for as long as you like. They don't need to reach `main`.

## Ready for `main`

- It runs from a fresh clone by following its README.
- The README shows a result: a lap time, a video or a comparison.
- It has no personal paths, passwords, raw data or training checkpoints. This repo is public.
- The README has a "Built by" section.

New project? Start from [docs/PROJECT_README_TEMPLATE.md](docs/PROJECT_README_TEMPLATE.md).

## Keeping credit

**Merge PRs that contain other people's commits with "Create a merge commit".** "Squash and merge" turns
everyone's commits into one, and "Rebase and merge" rewrites them.

- Bring work in by merging its branch. Copying files credits whoever copied them.
- Move folders in their own commit, with no other changes, so Git can follow each file's history.
- Worked on something together? End the commit message with `Co-authored-by: Name <email>`, using the
  email on their GitHub account.
- Check that your own commits link to your profile: `git config user.email` should be an email on your
  GitHub account.
- Testing, design, filming and ideas don't show up in commits. Put them under "Built by".
