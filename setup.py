"""Sets up the needed directories, that are not included in the Github respository"""

from pathlib import Path
import functions.settings as settings 

required_directories  = [
    settings.DATA_DIR, 
    settings.RAWDATA_DIR, 
    settings.RAWDATA_DIR / 'MI',
    settings.RAWDATA_DIR / 'Satlink',
    settings.RAWDATA_DIR / 'Satlink'/ 'Other Data',
    settings.DATA_DIR / 'Palmyra_Shapefiles', 
    settings.RAWDRIFTER_DIR, 
    settings.FIGURES_DIR, 
    settings.FIGURES_PAPER_DIR, 
    settings.CORE_DIR /'scripts' / 'forecasts' / 'output',
    settings.FORECAST_DIR,
    settings.FORECAST_DIR / 'skill_score_interpolated'
]

required_files = [ 
    settings.CORE_DIR /'scripts' / 'forecasts' / 'output'/ 'Output_log.txt'
]

def create_required_dirs(required_dirs:list[Path] = required_directories):
    good = 0 
    for dir in required_dirs:
        if not (dir.is_dir()):
            dir.mkdir()
            print(f'Make Directory at {dir}')
        else:
            good += 1
    if good == len(required_dirs):
        print('All needed Directories already exist')

def create_required_files(required_files: list[Path] = required_files):
    good = 0 
    for file in required_files:
        if not file.is_file():
            file.touch()
            print(f'created file at {file}')
        else:
            good += 1 
    if good == len(required_files):
        print('All needed Files already exist')

if __name__ == '__main__': 
    create_required_dirs(required_directories)
    create_required_files(required_files)
    print('sucess')