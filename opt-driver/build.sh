clang++ -fPIC -shared ApplyPeepholes.cpp -o libapply_peeps.so $(llvm-config --cxxflags --ldflags --libs core analysis passes) 
clang++ -fPIC -shared AssignBBId.cpp -o libassign_bbid.so $(llvm-config --cxxflags --ldflags --libs core analysis passes) 
clang++ -fPIC -shared DumpIRSlice.cpp -o dump_ir_slice.so $(llvm-config --cxxflags --ldflags --libs core analysis passes) 