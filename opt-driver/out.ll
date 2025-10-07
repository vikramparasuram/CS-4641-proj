; ModuleID = '1a088a32-9cc5-4a74-b287-609d1fa500fb.ll'
source_filename = "../ll/arith.ll"

define i32 @mul2_add0_xor(i32 %x, i32 %y) {
entry:
  %shl1 = shl i32 %x, 1
  %c = xor i32 %y, %y
  %d = add i32 %shl1, %c
  ret i32 %d, !bb.id !0, !bb.global !1, !bb.funcidx !1
}

!0 = !{!"mul2_add0_xor:0"}
!1 = !{i64 0}
