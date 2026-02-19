import pkg_resources
import sys
import os

def save_environment_versions(output_path):
    """Save relevant library and Python versions to environment.txt"""
    libs = [
        'scikit-learn',
        'xgboost',
        'sentence-transformers',
        'torch',
        'numpy',
        'pandas',
        'joblib'
    ]

    versions = {}

    # Save Python version separately
    versions['python'] = sys.version.split()[0]

    for lib in libs:
        try:
            versions[lib] = pkg_resources.get_distribution(lib).version
        except Exception:
            versions[lib] = 'not installed'

    os.makedirs(output_path, exist_ok=True)

    with open(f'{output_path}/environment.txt', 'w') as f:
        for lib, ver in versions.items():
            f.write(f'{lib}=={ver}\n')

    print(f"Saved environment versions to {output_path}/environment.txt")




def check_environment_compatibility(model_path):
    """Check if current environment matches training environment"""
    env_file = f'{model_path}/environment.txt'

    try:
        with open(env_file, 'r') as f:
            training_env = {}
            for line in f:
                if '==' in line:
                    lib, ver = line.strip().split('==')
                    training_env[lib] = ver

        print("\n" + "=" * 80)
        print("Checking environment compatibility...")
        print( "=" * 80)
        # ---- Python version check ----
        if 'python' in training_env:
            current_python = sys.version.split()[0]
            training_python = training_env['python']

            if current_python != training_python:
                print("⚠ WARNING: Python version mismatch")
                print(f"   Training: {training_python}")
                print(f"   Current:  {current_python}")
            else:
                print(f"✓ python: {current_python}")

        # ---- Library checks ----
        for lib, training_ver in training_env.items():
            if lib == 'python':
                continue

            try:
                current_ver = pkg_resources.get_distribution(lib).version
                if training_ver != current_ver:
                    print(f"⚠ WARNING: {lib} version mismatch")
                    print(f"   Training: {training_ver}")
                    print(f"   Current:  {current_ver}")
                else:
                    print(f"✓ {lib}: {current_ver}")
            except Exception:
                print(f"⚠ {lib} not installed (was {training_ver} during training)")

    except FileNotFoundError:
        print(f"No environment.txt found at {env_file}")
