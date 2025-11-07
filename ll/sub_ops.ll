define i32 @sub_ops(i32 %x, i32 %y) {
entry:
  %diff1 = sub i32 %x, %y
  %diff2 = sub i32 %diff1, 1
  %result = add i32 %diff2, 0
  ret i32 %result
}