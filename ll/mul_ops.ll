define i32 @mul_ops(i32 %a, i32 %b) {
entry:
  %mul1 = mul i32 %a, 2
  %mul2 = mul i32 %b, 4
  %sum = add i32 %mul1, %mul2
  ret i32 %sum
}