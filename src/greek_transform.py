# greek_transform.py
import torchvision.transforms.functional as TF

class GreekTransform:
    def __init__(self):
        pass

    def __call__(self, x):
        x = TF.rgb_to_grayscale(x)
        x = TF.affine(x, angle=0, translate=(0, 0), scale=36 / 128, shear=0)
        x = TF.center_crop(x, (28, 28))
        x = TF.invert(x)
        return x
