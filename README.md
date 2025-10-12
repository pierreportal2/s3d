# s3d

sketch to 3d using sam. draw something in paint, get a 3d model.

## install

```bash
pip install torch pillow
# + whatever sam package is called now
```

needs a decent gpu.

## usage

```bash
python sketch_to_3d.py drawing.png
```

outputs obj/glb/ply to `sam3d_outputs/`.

## tips

- clear outlines work better
- white background
- simple shapes first
- front/3/4 view

## notes

this is mostly experimental. results vary a lot depending on the sketch. simple geometric shapes work best, complex organic stuff not so much.

the sam model is huge so first run takes a while to download.
