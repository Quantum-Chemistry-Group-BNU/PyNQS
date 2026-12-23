#!/bin/bash
eFe2S2=-116.605609043
eFe4S4=-327.243261
eH50=-26.92609
eH12=-5.669548398125276
eH36=-17.01897043
eH18=-8.50739691691
eN2=-108.971457
eref=$eH18
scale=1
eref=0

for file in "$@";do
  if [ ! -f $file ]; then
     continue
  fi
  m=$(grep "<E>" $file -c)
  if [ -z $m ] || [ $m -eq 0 ]; then
    continue
  fi
  echo -n ${file}: " " ;
  core=$(grep "ecore:" -m1 $file | awk '{print $(NF)}')
  grep "^<E>" $file | tail -n 50 | awk -v E="$eref" -v core="$core" -v iter="$m" -v scale="$scale" '
    {
      sum+=$3
      values[NR]=$3
    }
    END {
      mean = sum/NR
      diff_sq_sum = 0
      for (i=1; i<=NR; i++) {
        diff_sq_sum += (values[i] - mean)^2
      }
      std_dev = sqrt(diff_sq_sum/(NR-1))
      printf "%.4f ± %.4f mHa (%d-iters)\n", ((mean - E + core) * scale), (std_dev * 1000), iter
    }'
done
