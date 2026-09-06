"""Convert actual OpenGL framebuffer captures into README media."""
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[1]
files=sorted((root/'build/capture').glob('frame-*.ppm'))
if not files: raise RuntimeError('Run the viewer with --capture build/capture first')
frames=[]
for f in files:
    with Image.open(f) as im:
        frames.append(im.resize((768,432)).convert('RGB'))
with Image.open(files[len(files)//2]) as im: im.save(root/'images/flocking.png')
frames[0].save(root/'images/flocking.gif',save_all=True,append_images=frames[1:],duration=50,loop=0,optimize=True)
print(f'Converted {len(files)} actual rendered frames.')
