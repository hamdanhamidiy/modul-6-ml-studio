from pathlib import Path
import json, shutil
from sklearn.metrics import f1_score

out = Path('/content/module6_image')
out.mkdir(exist_ok=True)
inputs_serving = keras.Input(shape=IMG_SIZE + (3,))
x_serving = inputs_serving
start = model.layers.index(model.get_layer('resnet_preprocess')) + 1
for layer in model.layers[start:]:
    x_serving = layer(x_serving, training=False) if isinstance(layer, (keras.Model, keras.layers.Dropout)) else layer(x_serving)
serving = keras.Model(inputs_serving, x_serving)
images_check, _ = next(iter(test_ds))
np.testing.assert_allclose(model(images_check, training=False).numpy(), serving(preprocess_input(tf.identity(images_check)), training=False).numpy(), rtol=1e-4, atol=1e-5)
serving.save(out / 'resnet101.keras')
meta = dict(classes=list(classes), image_size=list(IMG_SIZE), preprocessing='resnet_preprocess_input', accuracy=float(acc), macro_f1=float(f1_score(y_true,y_pred,average='macro')), test_size=int(len(y_true)), tensorflow_version=tf.__version__)
(out / 'image.json').write_text(json.dumps(meta, indent=2))
archive = shutil.make_archive('/content/module6_image', 'zip', out)
from google.colab import files
files.download(archive)
