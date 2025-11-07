define i32 @simple_loop(i32 %n) {
entry:
  %i = alloca i32
  %sum = alloca i32
  store i32 0, i32* %i
  store i32 0, i32* %sum
  br label %loop

loop:
  %i_val = load i32, i32* %i
  %cmp = icmp slt i32 %i_val, %n
  br i1 %cmp, label %body, label %exit

body:
  %sum_val = load i32, i32* %sum
  %mul = mul i32 %i_val, 2
  %new_sum = add i32 %sum_val, %mul
  store i32 %new_sum, i32* %sum
  %inc = add i32 %i_val, 1
  store i32 %inc, i32* %i
  br label %loop

exit:
  %result = load i32, i32* %sum
  ret i32 %result
}