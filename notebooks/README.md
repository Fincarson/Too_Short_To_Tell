# Notebooks

Name yours `NN-<yourname>-<topic>.ipynb`. One per person. Never edit someone else's:
Jupyter files are JSON and two people editing one produces an unmergeable conflict.

**Clear all outputs before committing** (Kernel > Restart & Clear All Outputs),
or the diff is thousands of lines of base64 image data.

## Colab bootstrap

First cell of any notebook you run on Colab:

```python
import os, sys

REPO = "https://github.com/Fincarson/Too_Short_To_Tell.git"
if not os.path.exists("/content/Too_Short_To_Tell"):
    !git clone {REPO} /content/Too_Short_To_Tell
%cd /content/Too_Short_To_Tell
!git pull
!pip install -q -r requirements.txt
sys.path.insert(0, "/content/Too_Short_To_Tell")
```

Colab's free tier disconnects on idle. Write scores to disk as you go, and save
checkpoints to Drive, so a timeout does not cost you a two-hour run.
