# LVRA line segmentation (Kraken 7.3)

Cuts a photo of handwriting into one image per text line, top line first, ready for the CRNN in `latvian_htr`.

It uses the baseline segmenter of [Kraken](https://github.com/mittagessen/kraken) 7.3 and the default
segmentation model that comes with it. Kraken is installed as a normal pip dependency, nothing from it is
copied into this folder.

The line images look like the ones the web app makes (`web-app/src/image/lineSegmentation.ts`):

* greyscale, black ink on pure white paper, lighting evened out
* only the line's own ink, parts of the lines above and below are removed
* tilted lines are turned level
* margin of 30% of the line height on the left and right, 25% on the top and bottom

## Why WSL2

Kraken needs `coremltools`, which only exists for Linux and macOS, up to Python 3.13. It cannot be installed
on Windows directly or on Python 3.14. WSL2 runs Ubuntu inside Windows, so the tool runs there with Python 3.13.
It is also the same kind of system a future segmentation server would use.

## Setup on Windows (once)

### 1. Install WSL2 with Ubuntu

Open **PowerShell as administrator** and run:

```
wsl --install -d Ubuntu-24.04
```

Restart the computer when asked. After the restart Ubuntu opens and asks for a new user name and password
(they are only for Ubuntu).

### 2. Install Python 3.13 in Ubuntu

Open **Ubuntu** from the Start menu and run:

```
sudo apt update
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.13 python3.13-venv
```

### 3. Go to the segmentation folder

Your Windows drives are under `/mnt/` in Ubuntu. For example, if LVRA-GOLD is in `C:\Users\Julija\LVRA-GOLD`:

```
cd /mnt/c/Users/Julija/LVRA-GOLD/segmentation
```

Use the real path of your LVRA-GOLD folder.

### 4. Create the environment and install Kraken

```
python3.13 -m venv ~/lvra-seg
source ~/lvra-seg/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The second `pip install` line installs the CPU version of PyTorch (about 1 GB less than the default GPU
version). Kraken itself is installed by the last line. All of this takes a few minutes.

The environment lives in your Ubuntu home folder (`~/lvra-seg`), not in the project, so nothing large ends up
in LVRA-GOLD.

## Use

Every time you open Ubuntu, first switch the environment on and go to the folder:

```
source ~/lvra-seg/bin/activate
cd /mnt/c/Users/Julija/LVRA-GOLD/segmentation
```

Then:

```
python segment.py photo.jpg
```

The lines are saved to `output/photo/line_01.png`, `line_02.png` and so on.

More examples:

```
python segment.py photo1.jpg photo2.png        # several photos, one folder each
python segment.py /mnt/c/Users/Julija/Pictures/test_photos     # every .jpg, .jpeg and .png in a folder
python segment.py photo.jpg --out results      # save to results/photo/ instead of output/photo/
```

Running a photo again replaces its old line images.

### Options

| Option | Meaning |
| --- | --- |
| `--out FOLDER` | where the line folders go (default `output`) |
| `--model FILE` | another Kraken segmentation model, for example a fine-tuned one (default: Kraken's own) |
| `--device cuda` | run on an NVIDIA GPU (default `cpu`) |

### Speed

On a normal laptop CPU, loading the model takes a few seconds and one photo takes about 10 to 20 seconds.
When you process a folder, the model is loaded only once.

## Testing the 95% target

1. Put 50 to 100 real photos (different people, paper, pens, lighting) in one folder.
2. Run `python segment.py that_folder`.
3. For every photo, check that each line came out whole: no cut letters or diacritics, no two lines in one
   image, no line missing.
4. Correct lines divided by all lines = the success rate.

If it stays below 95%, Kraken's model can be fine-tuned on your own photos with Kraken's training tool
(`ketos segtrain`), and the new model is then used with `--model`.

## Files

| File | What it is |
| --- | --- |
| `segment.py` | the tool |
| `requirements.txt` | `kraken==7.3` |
| `output/` | created when you run it, the line images |

## Credits

Kraken by Benjamin Kiessling and contributors, Apache License 2.0.
