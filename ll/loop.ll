; loop.ll
; A counting loop with arithmetic inside
define i32 @sum_loop(i32 %n) {
entry:
  %i = alloca i32, align 4
  %s = alloca i32, align 4
  store i32 0, i32* %i
  store i32 0, i32* %s
  br label %cond

cond:
  %iv = load i32, i32* %i
  %cmp = icmp slt i32 %iv, %n
  br i1 %cmp, label %body, label %end

body:
  %mul2 = mul i32 %iv, 2     ; can rewrite as shl i32 %iv, 1
  %sum  = load i32, i32* %s
  %new  = add i32 %sum, %mul2
  store i32 %new, i32* %s
  %inc  = add i32 %iv, 1
  store i32 %inc, i32* %i
  br label %cond

end:
  %res = load i32, i32* %s
  ret i32 %res
}
