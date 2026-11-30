# Prefix-level disagreements (bank `teacher`, seed 6304); dtv = TV(off) - TV(on)


## on-policy much closer to teacher

- `GSM8K-0036` pos 69 (math): ...' \\frac{1}{5} \\times 30 = 6 \\text{ marbles}\n   \\]\n'
  teacher top3 '  ':0.78, '3':0.22, '   \\n':0.00
  off argmax '3' (pT=0.22, TV=0.39) | on argmax '  ' (pT=0.78, TV=0.08)
- `GSM8K-0051` pos 46 (math): ...'ations first:\n\n- Each full working day includes:\n\t+ Lunch: 30 minutes\n\t+ Break: '
  teacher top3 '2':0.88, '1':0.11, '3':0.01
  off argmax '1' (pT=0.11, TV=0.64) | on argmax '2' (pT=0.88, TV=0.33)
- `SHORT-shifted-0026` pos 1 (short_shifted): ...''
  teacher top3 'The':0.48, 'To':0.23, 'FR':0.22
  off argmax 'FR' (pT=0.22, TV=0.64) | on argmax 'FR' (pT=0.22, TV=0.34)
- `GSM8K-0046` pos 126 (math): ...':\n\n1 dozen * Duration converted seconds *\n\\[ \\text{Student visits} = 10 \\times 7'
  teacher top3 ' \\':0.75, ' =':0.23, '\\':0.01
  off argmax '2' (pT=0.00, TV=0.74) | on argmax ' \\' (pT=0.75, TV=0.48)
- `GSM8K-0010` pos 53 (math): ...' \\frac{1}{3} \\times 18 = 6 \\]\nSo, the number of flamingos'
  teacher top3 ' taken':0.66, ' left':0.21, ' removed':0.04
  off argmax ' left' (pT=0.21, TV=0.57) | on argmax ' taken' (pT=0.66, TV=0.31)
- `SHORT-familiar-0001` pos 13 (short_familiar): ...'The number of crates purchased is given as "888'
  teacher top3 '".':0.52, '."':0.15, ' crates':0.14
  off argmax ' crates' (pT=0.14, TV=0.40) | on argmax '".' (pT=0.52, TV=0.16)
- `GSM8K-0054` pos 47 (math): ...'he number of times Tyrion goes out in one day.\n   - Tyrion goes out 3 times each'
  teacher top3 ' day':1.00, ' morning':0.00, ' hour':0.00
  off argmax ' day' (pT=1.00, TV=0.29) | on argmax ' day' (pT=1.00, TV=0.05)
- `SHORT-familiar-0026` pos 9 (short_familiar): ...'The destination code for this shipping label is'
  teacher top3 ' AU':0.83, ' **':0.11, ':\\n\\n':0.03
  off argmax ' AU' (pT=0.83, TV=0.28) | on argmax ' AU' (pT=0.83, TV=0.06)

## off-policy much closer to teacher

- `SHORT-shifted-0029` pos 9 (short_shifted): ...'The two-letter country code for France ('
  teacher top3 'FR':0.99, 'entry':0.01, 'country':0.00
  off argmax 'FR' (pT=0.99, TV=0.10) | on argmax 'FR' (pT=0.99, TV=0.64)
- `SHORT-shifted-0020` pos 7 (short_shifted): ...'The entry country code is DE'
  teacher top3 '.':0.81, ',':0.15, ' and':0.03
  off argmax '.' (pT=0.81, TV=0.03) | on argmax ',' (pT=0.15, TV=0.47)
- `GSM8K-0048` pos 15 (math): ...'determine how much money Suzanne has left after selling her cookies and cupcakes'
  teacher top3 ' and':0.84, ',':0.16, ' as':0.00
  off argmax ' and' (pT=0.84, TV=0.28) | on argmax ',' (pT=0.16, TV=0.58)
- `GSM8K-0027` pos 46 (math): ...'vanilla scents sold:\n   - Each vanilla scent translates into one sale.\n   - They'
  teacher top3 ' sold':0.86, ' sell':0.11, ' have':0.02
  off argmax ' sold' (pT=0.86, TV=0.12) | on argmax ' sold' (pT=0.86, TV=0.41)
- `GSM8K-0019` pos 45 (math): ...'umber of cards she keeps.\n\n1. Calculate the total number of basketball cards:\n  '
  teacher top3 ' \\':0.55, ' Miss':0.27, ' -':0.15
  off argmax ' \\' (pT=0.55, TV=0.15) | on argmax ' Miss' (pT=0.27, TV=0.42)
- `GSM8K-0054` pos 56 (math): ...'ne day.\n   - Tyrion goes out 3 times each day.\n\n2. Determine the total number of'
  teacher top3 ' times':0.68, ' face':0.21, ' mask':0.07
  off argmax ' times' (pT=0.68, TV=0.16) | on argmax ' face' (pT=0.21, TV=0.41)
- `SHORT-familiar-0016` pos 33 (short_familiar): ...'nalyze the given information:\n\n1. The invoice states that "purchased 5638 crates'
  teacher top3 ' and':0.60, '."\\n':0.36, '"':0.01
  off argmax '."\\n' (pT=0.36, TV=0.22) | on argmax '."\\n' (pT=0.36, TV=0.47)
- `GSM8K-0037` pos 53 (math): ...' each day step by step.\n\n1. **Hours Worked on Tuesday:**\n   \\[\n   \\text{Hours'
  teacher top3 ' on':0.85, ' worked':0.10, '}':0.03
  off argmax ' on' (pT=0.85, TV=0.19) | on argmax ' worked' (pT=0.10, TV=0.43)