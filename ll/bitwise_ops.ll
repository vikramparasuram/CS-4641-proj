define i32 @bitwise_ops(i32 %x, i32 %y) {
entry:
  %and_result = and i32 %x, %y
  %or_result = or i32 %x, %y
  %xor_result = xor i32 %and_result, %or_result
  %self_xor = xor i32 %x, %x
  ret i32 %xor_result
}