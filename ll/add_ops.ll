define i32 @add_ops(i32 %a, i32 %b, i32 %c) {
entry:
  %sum1 = add i32 %a, %b
  %sum2 = add i32 %sum1, %c
  %mul = mul i32 %sum2, 2
  ret i32 %mul
}