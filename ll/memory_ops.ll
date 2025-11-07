define i32 @memory_ops(i32* %ptr) {
entry:
  %val1 = load i32, i32* %ptr
  %mul = mul i32 %val1, 2
  %add = add i32 %mul, 0
  store i32 %add, i32* %ptr
  %val2 = load i32, i32* %ptr
  ret i32 %val2
}