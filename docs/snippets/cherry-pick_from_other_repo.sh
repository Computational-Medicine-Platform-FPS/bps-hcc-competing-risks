#!/bin/bash

# ==============================================================================
# Cherry-pick commits from another repository
# ==============================================================================
# How to add a remote repository to your current repo and cherry-pick specific 
# commits from it.
#
# This is meant to retrieve useful commits from other repositories based on this
# template.
#
# DISCLAIMER: This is a reference guide, not meant to be executed as-is.
# Replace placeholder values with your actual repository URLs and commit hashes.
# ==============================================================================

# -- 1. Add the remote repository -------------------------------------
git remote add other-repo https://github.com/user/other-repo.git

# -- 2. Fetch commits and branches from the remote --------------------
git fetch other-repo

# -- 3. View commits from the remote branch ---------------------------
# We need the sha of the commit we want
git nicelog --remotes=other-repo
# or
git log other-repo/main --oneline

# -- 4. Retrieve the changes from another repo ------------------------

# -- Cherry-pick --
# a specific commit
git cherry-pick abc123def
# Cherry-pick multiple commits (space-separated)
git cherry-pick abc123def 456ghi789 def012abc
# Cherry-pick a range of commits (oldest..newest)
git cherry-pick abc123def..xyz789abc

# -- Whole files --
# Bring config/settings.yml from repo 'other-repo' branch 'main' 
# to the current repo and branch
git checkout other-repo/main -- config/settings.yml
# Files will be staged, but not committed.
# Check changes
git diff --staged
# Commit them
git commit -m "Sync settings from template"

# -- Merge branches --
# This probably wont work, since git history could be unrelated
# Preview merge without actually merging (dry-run)
git merge --no-commit --no-ff other-repo/main
git merge --abort  # Abort the preview merge

# Merge a branch from the remote repository
git merge other-repo/main

# -- Optional: Remove the remote when done ----------------------------
git remote remove other-repo