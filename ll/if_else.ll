define i32 @if_else(i32 %x) {
entry:
  %cmp = icmp sgt i32 %x, 0
  br i1 %cmp, label %if_true, label %if_false

if_true:
  %mul = mul i32 %x, 2
  br label %end

if_false:
  %add = add i32 %x, 0
  br label %end

end:
  %result = phi i32 [ %mul, %if_true ], [ %add, %if_false ]
  ret i32 %result
}