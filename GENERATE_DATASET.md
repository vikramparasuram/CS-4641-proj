# How to Generate a Larger Dataset

## Option 1: Using Docker (Recommended)

This is the easiest and most reliable method:

```bash
# 1. Build the Docker image
docker build --no-cache -t llvm-pass:17 .

# 2. Run the dataset generation
docker run --rm \
  -v "$PWD/output:/app/output" \
  -v "$PWD:/app" \
  llvm-pass:17 \
  python3 opt-driver/driver.py
```

This will process all IR files in the `ll/` directory and generate `opt-driver/tmp.csv`.

**To get more samples:**
- Add more IR files to the `ll/` directory (we just added 10 more!)
- Each IR file will generate multiple samples as the driver slides a window over the code
- More complex IR files = more samples generated

## Option 2: Install LLVM Locally

If you prefer not to use Docker:

1. **Install LLVM 17:**
   ```bash
   # macOS
   brew install llvm@17
   
   # Or follow: https://apt.llvm.org/ for Linux
   ```

2. **Build the optimization passes:**
   ```bash
   cd opt-driver
   sh build.sh
   ```

3. **Generate dataset:**
   ```bash
   python3 opt-driver/driver.py
   ```

## Option 3: Generate More IR Files

Run the helper script to add more IR files:

```bash
python3 generate_more_ir.py
```

This will add 10+ new IR files with different patterns to the `ll/` directory.

## Current Status

- **IR files available:** 13 files in `ll/` directory
- **Expected samples:** Each file generates multiple samples (depends on code length and window size)
- **Window size:** Currently set to 4 instructions per sample

## Tips for Maximum Dataset Size

1. **Add more IR files** - Each file = more samples
2. **Use longer IR functions** - More instructions = more windows = more samples
3. **Vary the patterns** - Different optimization opportunities = better training data
4. **Run with Docker** - Ensures proper LLVM toolchain setup

## Quick Check

After generation, check your dataset size:
```bash
python3 dataset_loader.py
```

This will show you how many samples were generated.

