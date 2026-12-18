from pathlib import Path
Path('index.html').write_text(Path('template.html').read_text().replace('MODEL_DATA',Path('model.json').read_text()))
