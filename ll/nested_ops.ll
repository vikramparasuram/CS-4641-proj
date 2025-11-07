define i32 @nested_ops(i32 %a, i32 %b) {
entry:
  %mul = mul i32 %a, 2
  %add_zero = add i32 %mul, 0
  %sub = sub i32 %add_zero, %b
  %xor_self = xor i32 %a, %a
  %result = add i32 %sub, %xor_self
  ret i32 %result
}