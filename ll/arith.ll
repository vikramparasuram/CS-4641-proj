; arith.ll
; A simple arithmetic function with easy peephole opportunities
define i32 @mul2_add0_xor(i32 %x, i32 %y) {
entry:
  %a = mul i32 %x, 2        ; can rewrite as shl i32 %x, 1
  %b = add i32 %a, 0        ; can rewrite as %a
  %c = xor i32 %y, %y       ; can rewrite as 0
  %d = add i32 %b, %c
  ret i32 %d
}
