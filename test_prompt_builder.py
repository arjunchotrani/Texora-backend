"""Texora Prompt Builder Test"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.prompt_builder import prompt_builder

combos = [
    ("kurti", "mul_chanderi", "hands_joined", "baroque_palace", "indian_young", "editorial"),
    ("saree", "silk", "standing_front", "marble_floor", "indian_mature", "professional"),
    ("lehenga", "velvet", "dupatta_spread", "royal_durbar", "indian_bridal", "editorial"),
    ("anarkali", "georgette", "arms_open", "palace_interior", "indian_young", "professional"),
    ("kurti", "cotton", "walking", "garden_soft", "indian_young", "commerce"),
    ("sherwani", "silk", "sherwani_pose", "royal_durbar", "indian_groom", "editorial"),
    ("kurta_pajama", "cotton", "hands_folded_male", "haveli_courtyard", "indian_young_male", "professional"),
]

print("=" * 60)
print("TEXORA PROMPT BUILDER TEST")
print("=" * 60)

for i, combo in enumerate(combos):
    result = prompt_builder.build(*combo)
    print(f"\nCombo {i+1}: {combo[0]} + {combo[1]} + {combo[4]} + {combo[3]}")
    print(f"Tier: {combo[5]}")
    print(f"Prompt ({len(result['prompt'])} chars):")
    print(result['prompt'][:200] + "...")
    print(f"Negative ({len(result['negative_prompt'])} chars)")
    print("-" * 60)

print("\nAll combos tested successfully!")
