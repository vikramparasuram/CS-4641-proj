define i32 @complex_pattern(i32 %a, i32 %b, i32 %c) {
entry:
  %mul1 = mul i32 %a, 2
  %add1 = add i32 %mul1, 0
  %xor1 = xor i32 %b, %b
  %add2 = add i32 %add1, %xor1
  %mul2 = mul i32 %c, 4
  %result = add i32 %add2, %mul2
  ret i32 %result
}