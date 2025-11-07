define i32 @arith_variations(i32 %x) {
entry:
  %mul2 = mul i32 %x, 2
  %mul4 = mul i32 %x, 4
  %mul8 = mul i32 %x, 8
  %sum = add i32 %mul2, %mul4
  %result = add i32 %sum, %mul8
  ret i32 %result
}