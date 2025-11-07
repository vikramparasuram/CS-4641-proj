#!/usr/bin/env python3
"""
Helper script to generate more IR files for dataset generation.
This creates various LLVM IR files with different patterns to increase dataset size.
"""

import os

IR_TEMPLATES = [
    # Arithmetic operations
    ("""define i32 @add_ops(i32 %a, i32 %b, i32 %c) {
entry:
  %sum1 = add i32 %a, %b
  %sum2 = add i32 %sum1, %c
  %mul = mul i32 %sum2, 2
  ret i32 %mul
}""", "add_ops.ll"),

    ("""define i32 @sub_ops(i32 %x, i32 %y) {
entry:
  %diff1 = sub i32 %x, %y
  %diff2 = sub i32 %diff1, 1
  %result = add i32 %diff2, 0
  ret i32 %result
}""", "sub_ops.ll"),

    ("""define i32 @mul_ops(i32 %a, i32 %b) {
entry:
  %mul1 = mul i32 %a, 2
  %mul2 = mul i32 %b, 4
  %sum = add i32 %mul1, %mul2
  ret i32 %sum
}""", "mul_ops.ll"),

    # Bitwise operations
    ("""define i32 @bitwise_ops(i32 %x, i32 %y) {
entry:
  %and_result = and i32 %x, %y
  %or_result = or i32 %x, %y
  %xor_result = xor i32 %and_result, %or_result
  %self_xor = xor i32 %x, %x
  ret i32 %xor_result
}""", "bitwise_ops.ll"),

    # Control flow
    ("""define i32 @if_else(i32 %x) {
entry:
  %cmp = icmp sgt i32 %x, 0
  br i1 %cmp, label %if_true, label %if_false

if_true:
  %mul = mul i32 %x, 2
  br label %end

if_false:
  %add = add i32 %x, 0
  br label %end

end:
  %result = phi i32 [ %mul, %if_true ], [ %add, %if_false ]
  ret i32 %result
}""", "if_else.ll"),

    # Loops
    ("""define i32 @simple_loop(i32 %n) {
entry:
  %i = alloca i32
  %sum = alloca i32
  store i32 0, i32* %i
  store i32 0, i32* %sum
  br label %loop

loop:
  %i_val = load i32, i32* %i
  %cmp = icmp slt i32 %i_val, %n
  br i1 %cmp, label %body, label %exit

body:
  %sum_val = load i32, i32* %sum
  %mul = mul i32 %i_val, 2
  %new_sum = add i32 %sum_val, %mul
  store i32 %new_sum, i32* %sum
  %inc = add i32 %i_val, 1
  store i32 %inc, i32* %i
  br label %loop

exit:
  %result = load i32, i32* %sum
  ret i32 %result
}""", "simple_loop.ll"),

    # Memory operations
    ("""define i32 @memory_ops(i32* %ptr) {
entry:
  %val1 = load i32, i32* %ptr
  %mul = mul i32 %val1, 2
  %add = add i32 %mul, 0
  store i32 %add, i32* %ptr
  %val2 = load i32, i32* %ptr
  ret i32 %val2
}""", "memory_ops.ll"),

    # Complex patterns
    ("""define i32 @complex_pattern(i32 %a, i32 %b, i32 %c) {
entry:
  %mul1 = mul i32 %a, 2
  %add1 = add i32 %mul1, 0
  %xor1 = xor i32 %b, %b
  %add2 = add i32 %add1, %xor1
  %mul2 = mul i32 %c, 4
  %result = add i32 %add2, %mul2
  ret i32 %result
}""", "complex_pattern.ll"),

    # More arithmetic variations
    ("""define i32 @arith_variations(i32 %x) {
entry:
  %mul2 = mul i32 %x, 2
  %mul4 = mul i32 %x, 4
  %mul8 = mul i32 %x, 8
  %sum = add i32 %mul2, %mul4
  %result = add i32 %sum, %mul8
  ret i32 %result
}""", "arith_variations.ll"),

    # Nested operations
    ("""define i32 @nested_ops(i32 %a, i32 %b) {
entry:
  %mul = mul i32 %a, 2
  %add_zero = add i32 %mul, 0
  %sub = sub i32 %add_zero, %b
  %xor_self = xor i32 %a, %a
  %result = add i32 %sub, %xor_self
  ret i32 %result
}""", "nested_ops.ll"),
]

def generate_ir_files(output_dir="ll"):
    """Generate multiple IR files to increase dataset size."""
    os.makedirs(output_dir, exist_ok=True)
    
    generated = []
    for ir_content, filename in IR_TEMPLATES:
        filepath = os.path.join(output_dir, filename)
        if not os.path.exists(filepath):  # Don't overwrite existing files
            with open(filepath, 'w') as f:
                f.write(ir_content)
            generated.append(filename)
        else:
            print(f"Skipping {filename} (already exists)")
    
    if generated:
        print(f"Generated {len(generated)} new IR files:")
        for f in generated:
            print(f"  - {f}")
        print(f"\nTotal IR files in {output_dir}/: {len(os.listdir(output_dir))}")
    else:
        print("No new files generated (all already exist)")
    
    return generated

if __name__ == "__main__":
    generate_ir_files()

