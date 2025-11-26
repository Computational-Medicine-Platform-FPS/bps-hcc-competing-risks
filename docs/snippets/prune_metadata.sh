# Sometimes you occupy too many inodes with the combination of pixi, git and dvc
# This will prevent you from operating normally with git and dvc
# i.e. you might have enough memory to store that data but not enough inodes to save all small files

# To check this in btrfs systems do:
btrfs filesystem df /

# The MetaData row will tell you if you do not have enough space left

# ==> To solve this

# 1. check the inode count in the current folder
du -a -d 1 --inodes . | sort -rn | head -30

# -> This will let you identify folder with a high number of inodes occupied.

# do a normal clean of dvc and git
dvc gc --workspace 
git gc

# If this is not enough, you can delete the .dvc/tmp/ folder
rm -rf .dvc/tmp/*

# (!) Beware this will delete any experiment in your local folder
# -> Save everything you want to keep first to the remove with
dvc exp push -r dvc_remote origin <exp_name>

# Another good candidate is the pixi or conda environment, if you have many repositories you want to keep
# but are not currently in use you can delete the environment. You can always recreate later if needed.
pixi clean
# Or
rm -rf .venv/

# Pixi also generates a cache in your home folder, at .cache/rattler/
# This can get quite big if you have several projects
# It is safe to delete
rm -rf ~/.cache/rattler/