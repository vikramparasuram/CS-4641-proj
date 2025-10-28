# CNN Compiler Pass
The job of a compiler is to take front-end user code (ie C, Python, Java, etc), and translate it into assembly instructions that can be interpreted by a chip. There are multiple ways to write a given user program as assembly, with the goal being to find the most optimal assembly program for a given C program. With this project, we aim to find more efficient ways to compile a program through the use of Machine Learning.

## Dataset Generation
### With Docker (Recomended)
First build the docker image:
```docker build --no-cache -t llvm-pass:17 .```
Next, run it:
```
docker run --rm \                        
  -v "$PWD/output:/app/output" \
  -v "$PWD:/app" \
  llvm-pass:17 \
  python3 opt-driver/driver.py
```
This should generate a ````tmp.csv`` file in the root directory. This is your data.
### Raw (probably doesnt work)
To generate the dataset, first change directory:
```
cd opt-driver
```
Then, youll need to build the custom llvm optimization passes as shared objects, by running the build script (note that if you do not have llvm installed you'll need to install llvm for [mac](https://formulae.brew.sh/formula/llvm) or [windows](https://llvm.org/docs/GettingStartedVS.html)):
```
sh build.sh
```
If the build runs successfully, you can now run driver.py to generate the dataset (make sure you are running python 3.11+):
```
python driver.py
```
This should generate the file: 
```
opt-driver/tmp.csv
```

### Loading the dataset
In order to load the dataset, you can change directory back into the root of the project and run:
```
python dataset_loader.py
```