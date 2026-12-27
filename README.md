## Usage

```python
from resselt import load_from_file
from resr.tiling import process_tiles, ExactTileSize
from pepeline import read, save

model = load_from_file('4x_spanplus.pth')

tiler = ExactTileSize(512)

img = read('image.png')
img = process_tiles(
    img,
    tiler=tiler,
    model=model,
    model_scale=model.parameters_info.upscale,
    target_scale=None,  # times the source size, e.g. 2 with a 4x model; None is the model's own scale
)
save(img, 'output.png')
```