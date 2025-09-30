; mixed.ll
; Mix of arithmetic and branches for variety
define i32 @mixed_ops(i32 %a, i32 %b) {
entry:
  %cond = icmp eq i32 %a, %b
  br i1 %cond, label %eqcase, label %neqcase

eqcase:
  %mul = mul i32 %a, 2        ; candidate for shl
  %add = add i32 %mul, 0      ; candidate for add0_elim
  br label %merge

neqcase:
  %x = xor i32 %a, %a         ; candidate for xor_self_zero
  br label %merge

merge:
  %phi = phi i32 [ %add, %eqcase ], [ %x, %neqcase ]
  ret i32 %phi
}
