#!/usr/bin/env python3
"""
Create better training data with more complex and realistic IR patterns.
This generates IR code that has more feature diversity and better represents
real compiler optimization scenarios.
"""

import random

def generate_class_0_samples(count=50):
    """Class 0: mul2shl - multiply by 2 (should use shift left)"""
    samples = []
    templates = [
        # Simple mul by 2
        "define i32 @mul2_{i}(i32 %x) {{\nentry:\n  %a = mul i32 %x, 2\n  ret i32 %a\n}}",
        
        # Mul by 2 with other operations
        "define i32 @mul2_add_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = mul i32 %x, 2\n  %b = add i32 %a, %y\n  ret i32 %b\n}}",
        
        # Multiple mul by 2
        "define i32 @mul2_double_{i}(i32 %x) {{\nentry:\n  %a = mul i32 %x, 2\n  %b = mul i32 %a, 2\n  ret i32 %b\n}}",
        
        # Mul by 2 in complex expression
        "define i32 @mul2_complex_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = mul i32 %x, 2\n  %b = sub i32 %a, %y\n  %c = add i32 %b, 1\n  ret i32 %c\n}}",
        
        # Mul by 2 with load/store
        "define i32 @mul2_mem_{i}(i32* %ptr) {{\nentry:\n  %val = load i32, i32* %ptr\n  %a = mul i32 %val, 2\n  store i32 %a, i32* %ptr\n  ret i32 %a\n}}",
        
        # Mul by 2 with comparison
        "define i32 @mul2_cmp_{i}(i32 %x) {{\nentry:\n  %a = mul i32 %x, 2\n  %cmp = icmp sgt i32 %a, 0\n  %sel = select i1 %cmp, i32 %a, i32 0\n  ret i32 %sel\n}}",
        
        # Mul by 2 in loop-like pattern
        "define i32 @mul2_loop_{i}(i32 %x, i32 %n) {{\nentry:\n  %a = mul i32 %x, 2\n  %cmp = icmp slt i32 %a, %n\n  br i1 %cmp, label %body, label %end\nbody:\n  %b = mul i32 %a, 2\n  br label %end\nend:\n  %result = phi i32 [ %a, %entry ], [ %b, %body ]\n  ret i32 %result\n}}",
        
        # Mul by 2 with bitwise ops
        "define i32 @mul2_bitwise_{i}(i32 %x) {{\nentry:\n  %a = mul i32 %x, 2\n  %b = and i32 %a, 255\n  ret i32 %b\n}}",
    ]
    
    for i in range(count):
        template = random.choice(templates)
        samples.append((template.format(i=i), 0))
    
    return samples

def generate_class_1_samples(count=50):
    """Class 1: andmask2trunc - and operations"""
    samples = []
    templates = [
        # Simple and
        "define i32 @and_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = and i32 %x, %y\n  ret i32 %a\n}}",
        
        # And with constant mask
        "define i32 @and_mask_{i}(i32 %x) {{\nentry:\n  %a = and i32 %x, 255\n  ret i32 %a\n}}",
        
        # And with different masks
        "define i32 @and_mask31_{i}(i32 %x) {{\nentry:\n  %a = and i32 %x, 31\n  ret i32 %a\n}}",
        
        # Multiple and operations
        "define i32 @and_double_{i}(i32 %x) {{\nentry:\n  %a = and i32 %x, 255\n  %b = and i32 %a, 15\n  ret i32 %b\n}}",
        
        # And with arithmetic
        "define i32 @and_arith_{i}(i32 %x) {{\nentry:\n  %a = and i32 %x, 31\n  %b = add i32 %a, 1\n  ret i32 %b\n}}",
        
        # And with or/xor
        "define i32 @and_bitwise_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = and i32 %x, %y\n  %b = or i32 %a, %x\n  ret i32 %b\n}}",
        
        # And with memory
        "define i32 @and_mem_{i}(i32* %ptr) {{\nentry:\n  %val = load i32, i32* %ptr\n  %a = and i32 %val, 255\n  store i32 %a, i32* %ptr\n  ret i32 %a\n}}",
        
        # And with comparison
        "define i32 @and_cmp_{i}(i32 %x) {{\nentry:\n  %a = and i32 %x, 31\n  %cmp = icmp eq i32 %a, 0\n  %sel = select i1 %cmp, i32 0, i32 %a\n  ret i32 %sel\n}}",
        
        # And with shift
        "define i32 @and_shift_{i}(i32 %x) {{\nentry:\n  %a = and i32 %x, 255\n  %b = shl i32 %a, 2\n  ret i32 %b\n}}",
    ]
    
    for i in range(count):
        template = random.choice(templates)
        samples.append((template.format(i=i), 1))
    
    return samples

def generate_class_2_samples(count=50):
    """Class 2: add0 - add with 0 (should be eliminated)"""
    samples = []
    templates = [
        # Simple add 0
        "define i32 @add0_{i}(i32 %x) {{\nentry:\n  %a = add i32 %x, 0\n  ret i32 %a\n}}",
        
        # Add 0 with other operations
        "define i32 @add0_add_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = add i32 %x, 0\n  %b = add i32 %a, %y\n  ret i32 %b\n}}",
        
        # Multiple add 0
        "define i32 @add0_double_{i}(i32 %x) {{\nentry:\n  %a = add i32 %x, 0\n  %b = add i32 %a, 0\n  ret i32 %b\n}}",
        
        # Add 0 in complex expression
        "define i32 @add0_complex_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = add i32 %x, 0\n  %b = mul i32 %a, 2\n  %c = add i32 %b, %y\n  ret i32 %c\n}}",
        
        # Add 0 with memory
        "define i32 @add0_mem_{i}(i32* %ptr) {{\nentry:\n  %val = load i32, i32* %ptr\n  %a = add i32 %val, 0\n  store i32 %a, i32* %ptr\n  ret i32 %a\n}}",
        
        # Add 0 with comparison
        "define i32 @add0_cmp_{i}(i32 %x) {{\nentry:\n  %a = add i32 %x, 0\n  %cmp = icmp sgt i32 %a, 0\n  %sel = select i1 %cmp, i32 %a, i32 0\n  ret i32 %sel\n}}",
        
        # Add 0 + 0 (both operands)
        "define i32 @add0_both_{i}(i32 %x) {{\nentry:\n  %a = add i32 0, %x\n  ret i32 %a\n}}",
        
        # Add 0 with bitwise
        "define i32 @add0_bitwise_{i}(i32 %x) {{\nentry:\n  %a = add i32 %x, 0\n  %b = and i32 %a, 255\n  ret i32 %b\n}}",
        
        # Add 0 in phi
        "define i32 @add0_phi_{i}(i32 %x, i1 %cond) {{\nentry:\n  %a = add i32 %x, 0\n  br i1 %cond, label %true, label %false\ntrue:\n  br label %end\nfalse:\n  br label %end\nend:\n  %result = phi i32 [ %a, %true ], [ %x, %false ]\n  ret i32 %result\n}}",
    ]
    
    for i in range(count):
        template = random.choice(templates)
        samples.append((template.format(i=i), 2))
    
    return samples

def generate_class_3_samples(count=50):
    """Class 3: xor_self_zero - xor with self (should be 0)"""
    samples = []
    templates = [
        # Simple xor self
        "define i32 @xor_self_{i}(i32 %x) {{\nentry:\n  %a = xor i32 %x, %x\n  ret i32 %a\n}}",
        
        # Xor self with other operations
        "define i32 @xor_self_add_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = xor i32 %x, %x\n  %b = add i32 %a, %y\n  ret i32 %b\n}}",
        
        # Multiple xor self
        "define i32 @xor_self_double_{i}(i32 %x) {{\nentry:\n  %a = xor i32 %x, %x\n  %b = xor i32 %a, %x\n  ret i32 %b\n}}",
        
        # Xor self in complex expression
        "define i32 @xor_self_complex_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = xor i32 %x, %x\n  %b = mul i32 %y, 2\n  %c = add i32 %a, %b\n  ret i32 %c\n}}",
        
        # Xor self with memory
        "define i32 @xor_self_mem_{i}(i32* %ptr) {{\nentry:\n  %val = load i32, i32* %ptr\n  %a = xor i32 %val, %val\n  store i32 %a, i32* %ptr\n  ret i32 %a\n}}",
        
        # Xor self with comparison
        "define i32 @xor_self_cmp_{i}(i32 %x) {{\nentry:\n  %a = xor i32 %x, %x\n  %cmp = icmp eq i32 %a, 0\n  %sel = select i1 %cmp, i32 0, i32 1\n  ret i32 %sel\n}}",
        
        # Xor self with different variable
        "define i32 @xor_self_var_{i}(i32 %x, i32 %y) {{\nentry:\n  %a = xor i32 %y, %y\n  %b = add i32 %x, %a\n  ret i32 %b\n}}",
        
        # Xor self with bitwise
        "define i32 @xor_self_bitwise_{i}(i32 %x) {{\nentry:\n  %a = xor i32 %x, %x\n  %b = and i32 %a, 255\n  ret i32 %b\n}}",
        
        # Xor self in phi
        "define i32 @xor_self_phi_{i}(i32 %x, i1 %cond) {{\nentry:\n  %a = xor i32 %x, %x\n  br i1 %cond, label %true, label %false\ntrue:\n  br label %end\nfalse:\n  br label %end\nend:\n  %result = phi i32 [ %a, %true ], [ 0, %false ]\n  ret i32 %result\n}}",
    ]
    
    for i in range(count):
        template = random.choice(templates)
        samples.append((template.format(i=i), 3))
    
    return samples

def write_dataset(samples, output_path="opt-driver/tmp.csv"):
    """Write samples in the dataset format."""
    # Shuffle samples for better distribution
    import random
    random.shuffle(samples)
    
    with open(output_path, 'w') as f:
        for ir_text, label in samples:
            # Format: <IR_TEXT> ; <LABEL> ;;
            f.write(f"{ir_text} ; {label} ;;\n")
    
    print(f"Created dataset with {len(samples)} samples")
    
    # Show label distribution
    from collections import Counter
    labels = [label for _, label in samples]
    label_counts = Counter(labels)
    print(f"\nLabel distribution:")
    for label in sorted(label_counts.keys()):
        print(f"  Class {label}: {label_counts[label]} samples ({100*label_counts[label]/len(samples):.1f}%)")
    
    print(f"\nSaved to {output_path}")

if __name__ == "__main__":
    # Generate 50 samples per class = 200 total
    all_samples = []
    all_samples.extend(generate_class_0_samples(50))
    all_samples.extend(generate_class_1_samples(50))
    all_samples.extend(generate_class_2_samples(50))
    all_samples.extend(generate_class_3_samples(50))
    
    write_dataset(all_samples)

