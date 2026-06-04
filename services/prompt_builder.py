"""Prompt builder for garment generation descriptors."""

from utils.logger import logger


MODEL_MODULES = {
    "indian_young": """Indian female model, dark hair pulled back
    in elegant bun, wheatish Indian skin tone, sharp ethnic features,
    gold chandelier earrings, bindi, subtle traditional makeup,
    confident graceful expression""",

    "indian_mature": """Indian female model, mature dignified look,
    dark hair neatly styled, wheatish skin tone,
    elegant traditional jewelry, subtle makeup,
    sophisticated refined expression, 35-45 age look""",

    "indian_bridal": """Indian bridal model, heavy traditional jewelry,
    maang tikka, nath, elaborate bridal makeup,
    dark hair in bridal bun with flowers,
    regal bridal expression, stunning bridal look""",

    "indian_premium": """Indian female high fashion model,
    editorial look, dark hair styled artistically,
    wheatish skin, couture jewelry,
    avant-garde ethnic styling, Vogue India cover quality""",

    "indian_young_male": """Indian male model, dark hair,
    wheatish skin tone, sharp Indian features,
    clean shaven or light stubble,
    confident dignified stance, subtle traditional look""",

    "indian_groom": """Indian groom model, regal appearance,
    sharp features, formal ethnic styling,
    confident royal stance, traditional groom look""",
}

GARMENT_MODULES = {
    "kurti": {
        "silk": "elegant Indian kurta set with dupatta, pure silk fabric with natural sheen, lightweight flowing drape",
        "mul_chanderi": "elegant Indian kurta set with dupatta, Mul Chanderi silk fabric with natural sheen, lightweight flowing drape",
        "georgette": "elegant Indian kurta set with dupatta, flowing georgette fabric, soft matte drape",
        "cotton": "stylish Indian kurta set, breathable cotton fabric, crisp natural texture",
        "rayon": "stylish Indian kurta set, soft rayon fabric, comfortable flowing drape",
        "chiffon": "elegant Indian kurta set with dupatta, sheer lightweight chiffon, airy delicate fabric",
        "velvet": "luxurious Indian kurta set, rich velvet fabric with plush texture, deep tones",
        "default": "elegant Indian kurta set with dupatta, quality ethnic fabric",
    },
    "saree": {
        "silk": "graceful Indian saree with intricate draping, pure silk with natural sheen, rich flowing pallu",
        "georgette": "elegant Indian saree, flowing georgette fabric, soft matte drape, graceful pallu",
        "chiffon": "delicate Indian saree, sheer lightweight chiffon, airy flowing fabric, soft pallu",
        "cotton": "traditional Indian saree, breathable cotton fabric, crisp natural drape",
        "default": "graceful Indian saree with elegant draping, quality ethnic fabric",
    },
    "anarkali": {
        "silk": "flowing Anarkali suit with layered skirt, pure silk fabric, fitted bodice, ornate neckline",
        "georgette": "flowing Anarkali suit, georgette fabric with gentle flow, soft drape, layered skirt",
        "chiffon": "flowing Anarkali suit, sheer chiffon fabric, airy layered skirt, delicate drape",
        "cotton": "Anarkali suit, breathable cotton fabric, comfortable layered silhouette",
        "default": "flowing Anarkali suit with layered skirt, quality ethnic fabric",
    },
    "lehenga": {
        "silk": "bridal lehenga with voluminous skirt, pure silk fabric, embroidered choli, flowing dupatta",
        "velvet": "luxurious lehenga with voluminous skirt, rich velvet fabric, heavy embroidered choli",
        "georgette": "elegant lehenga with voluminous skirt, flowing georgette fabric, graceful dupatta",
        "net": "bridal lehenga, layered net fabric, voluminous skirt, embroidered choli",
        "default": "bridal lehenga with voluminous skirt, quality ethnic fabric, flowing dupatta",
    },
    "salwar": {
        "silk": "traditional salwar kameez with dupatta, silk fabric, tailored fit, ethnic embroidery",
        "georgette": "salwar kameez with dupatta, flowing georgette, soft ethnic styling",
        "cotton": "comfortable salwar kameez with dupatta, breathable cotton, everyday ethnic wear",
        "default": "traditional salwar kameez with dupatta, quality ethnic fabric",
    },
    "bridal": {
        "silk": "grand bridal ensemble, heavy silk fabric, elaborate zari work, full bridal styling",
        "velvet": "grand bridal ensemble, luxurious velvet, heavy embroidery, regal bridal look",
        "net": "grand bridal ensemble, layered net fabric, heavy embellishments, full bridal styling",
        "default": "grand bridal ensemble with heavy embroidery, full bridal styling",
    },
    "sherwani": {
        "silk": "royal sherwani with ornate embroidery, pure silk fabric, fitted silhouette, groom styling",
        "velvet": "luxurious sherwani, rich velvet fabric, heavy embroidery, regal groom look",
        "default": "elegant sherwani with embroidery, quality ethnic fabric, formal groom styling",
    },
    "kurta_pajama": {
        "silk": "elegant kurta pajama set, pure silk fabric, subtle embroidery, traditional styling",
        "cotton": "comfortable kurta pajama set, breathable cotton, clean ethnic styling",
        "default": "traditional kurta pajama set, quality fabric, ethnic styling",
    },
}

EMBROIDERY_MODULES = {
    "silk": """preserve exact gold zari embroidery on neckline,
    preserve center line embroidery pattern exactly,
    preserve scalloped dupatta border with gold work,
    preserve scattered butti motifs on fabric,
    preserve sleeve border gold embroidery,
    preserve metallic thread sheen and reflection""",

    "mul_chanderi": """preserve exact gold zari embroidery placement,
    preserve delicate thread work on silk chanderi,
    preserve neckline embroidery exactly,
    preserve border embroidery pattern,
    preserve scattered motifs""",

    "georgette": """preserve exact embroidery placement,
    preserve delicate thread work on flowing fabric,
    preserve border embroidery pattern,
    preserve scattered motifs, do not alter embroidery design""",

    "chiffon": """preserve delicate embroidery on sheer fabric,
    preserve thread work placement exactly,
    preserve border work, maintain fabric transparency,
    preserve subtle embroidery details""",

    "cotton": """preserve embroidery placement exactly,
    preserve matte embroidery texture,
    preserve printed or hand-worked design,
    preserve border work, preserve butti placement""",

    "velvet": """preserve raised embroidery texture on velvet,
    preserve zari work relief, preserve heavy embroidery placement,
    do not flatten embroidery details,
    preserve 3D embroidery effect""",

    "net": """preserve embroidery on net fabric,
    preserve thread work and sequin placement,
    preserve border embellishments,
    maintain fabric transparency with embroidery""",

    "default": """preserve exact embroidery placement,
    preserve all embroidery details,
    do not alter or add embroidery patterns""",
}

POSE_MODULES = {
    "standing_front": "full body shot, standing straight facing camera, natural relaxed stance, full length visible head to toe, confident posture",
    "hands_joined": "full body shot, hands gently joined at front, elegant confident stance, graceful posture, full length visible",
    "arms_open": "full body shot, arms slightly open and away from body, relaxed elegant stance, dupatta flowing naturally, full length visible",
    "hands_on_hip": "full body shot, one hand gently on hip, confident ethnic pose, slight body angle, natural stance",
    "walking": "full body shot, mid-walk elegant pose, one foot forward, natural movement captured, dupatta in natural motion",
    "dupatta_spread": "full body shot, one hand holding dupatta spread wide, elegant display pose, full garment and dupatta visible",
    "dupatta_flying": "full body shot, dupatta flowing and flying naturally, dynamic pose, fabric in natural motion, elegant ethnic movement",
    "sitting_chair": "three-quarter body shot, elegantly seated on chair, kurti and dupatta naturally arranged, dignified seated ethnic pose",
    "hands_folded_male": "full body shot, standing tall, hands folded at front, dignified confident pose, full body visible",
    "one_hand_pocket": "full body shot, standing, one hand in pocket, casual confident ethnic pose, natural stance",
    "sherwani_pose": "full body shot, standing tall, slight turn, one hand on sherwani, regal groom pose, full body visible",
}

BACKGROUND_MODULES = {
    "baroque_palace": """grand European baroque palace interior,
    ornate white marble Roman pillars with carved details,
    dried pampas grass arrangements on right side,
    warm amber candle light from background,
    golden bokeh lights in far background,
    antique brass vases""",

    "palace_interior": """grand Indian palace interior,
    ornate Rajasthani arches, warm golden ambient light,
    marble floor reflections, royal ethnic decor,
    carved stone columns""",

    "luxury_interior": """high-end luxury interior,
    cream marble floor, tall arched windows,
    soft diffused lighting, minimal modern Indian aesthetic,
    warm neutral tones""",

    "garden_soft": """lush soft-focus garden, bokeh greenery,
    natural gentle daylight, fresh outdoor ethnic setting,
    subtle floral elements in background""",

    "festive_red": """vibrant festive red and gold background,
    celebration atmosphere, warm golden tones,
    marigold flower arrangements, diyas, festive ethnic decor""",

    "marble_floor": """pristine white marble floor with reflections,
    elegant minimal setting, clean luxury backdrop,
    subtle shadow, premium product photography feel""",

    "outdoor_natural": """serene outdoor setting,
    natural golden hour daylight, neutral foliage background,
    warm soft sunlight, fresh ethnic outdoor campaign""",

    "minimal_grey": """neutral warm grey gradient background,
    minimal clean aesthetic, professional product photography,
    soft even lighting, no distractions""",

    "haveli_courtyard": """traditional Indian haveli courtyard,
    warm sandstone architecture and pillars,
    marigold decorations, string lights,
    golden evening glow""",

    "royal_durbar": """royal Indian durbar hall interior,
    ornate gold and red throne room decor,
    grand carved pillars, regal chandeliers,
    deep jewel tone atmosphere""",
}

LIGHTING_MODULES = {
    "commerce": "bright even lighting, clear product visibility, no harsh shadows, e-commerce catalog quality, clean product photography",
    "professional": "soft studio lighting, gentle flattering shadows, 3-point light setup, warm natural skin tones, polished ethnic catalog quality",
    "editorial": "cinematic shallow depth of field, 85mm portrait lens look, dramatic yet flattering shadows, warm golden ambient, sharp focus on embroidery details, Vogue India magazine quality, ultra photorealistic, 8k resolution",
}

COMBINATION_OVERRIDES = {
    ("kurti", "cotton", "garden_soft"): "natural daylight, fresh outdoor feel, casual ethnic, everyday wear look, bright and airy",
    ("kurti", "rayon", "minimal_grey"): "clean product photography, bright even light, catalog ready, minimal distraction",
    ("lehenga", "silk", "festive_red"): "grand festive lighting, warm golden glow, celebration mood, wedding campaign feel",
    ("lehenga", "velvet", "baroque_palace"): "dramatic royal lighting, ultimate luxury, regal grandeur, bridal couture campaign",
    ("bridal", "velvet", "baroque_palace"): "ultimate bridal editorial, Vogue India cover quality, royal wedding campaign",
    ("bridal", "silk", "royal_durbar"): "grand royal bridal, ultimate luxury, regal Indian wedding campaign",
    ("saree", "chiffon", "outdoor_natural"): "golden hour, soft natural light, graceful ethnic, flowing chiffon movement",
    ("saree", "silk", "marble_floor"): "pristine luxury, timeless ethnic elegance, classical Indian aesthetic",
    ("anarkali", "georgette", "baroque_palace"): "festive editorial, warm celebration feel, Anarkali in full elegant flow",
    ("sherwani", "velvet", "royal_durbar"): "regal groom editorial, royal wedding campaign, ultimate masculine ethnic",
    ("kurta_pajama", "cotton", "haveli_courtyard"): "natural ethnic man, everyday elegance, traditional courtyard feel",
}

NEGATIVE_BASE = """western model, blonde hair, blue eyes,
fair caucasian skin, changed embroidery pattern,
altered neckline design, missing gold work,
different border design, distorted garment,
extra limbs, missing limbs, watermark,
text overlay, low quality, blurry, pixelated,
mannequin visible, stand visible, hanger visible,
duplicate elements, unrealistic proportions"""

CATEGORY_NEGATIVE = {
    "saree": "pants visible, kurti style neckline, no pallu, western dress, salwar cut, missing draping",
    "kurti": "lehenga skirt, saree draping, western top, missing dupatta when dupatta set",
    "anarkali": "short kurti, western dress, flat silhouette, missing Anarkali flare",
    "lehenga": "simple salwar, western skirt, missing blouse, incorrect lehenga flare, kurti only",
    "salwar": "missing dupatta, western pants, lehenga style, saree draping",
    "bridal": "casual wear, simple kurti, western elements, minimal jewelry, plain background",
    "sherwani": "casual shirt, western suit, missing buttons, kurta without sherwani cut",
    "kurta_pajama": "western pants, jeans, western shirt, no pajama visible",
}

FABRIC_NEGATIVE = {
    "silk": "matte fabric, rough texture, dull finish, flat appearance, no sheen",
    "mul_chanderi": "heavy fabric, rough texture, no sheen, dull appearance",
    "georgette": "stiff fabric, heavy drape, no movement, rough texture",
    "chiffon": "heavy fabric, opaque material, stiff drape, thick cloth",
    "cotton": "shiny fabric, silk sheen, heavy formal drape, synthetic appearance",
    "velvet": "sheer fabric, lightweight look, thin material, no texture depth",
    "net": "opaque fabric, no transparency, heavy cloth, missing embellishment depth",
    "default": "wrong fabric texture, incorrect drape",
}


class PromptBuilder:
    """Builds generation prompts based on category, fabric, pose, background, model type, and tier."""

    def build(
        self,
        category: str,
        fabric: str,
        pose: str,
        background: str,
        model_type: str = "indian_young",
        tier: str = "commerce",
    ) -> dict:
        """Build prompt and negative_prompt for the given combination.

        Args:
            category: Garment category key.
            fabric: Fabric type key.
            pose: Pose key.
            background: Background key.
            model_type: Model descriptor key.
            tier: Generation tier key (commerce/professional/editorial).

        Returns:
            Dict with 'prompt' and 'negative_prompt' keys.
        """
        try:
            fabric_family = self._get_fabric_family(fabric)
            garment_desc = self._get_garment_desc(category, fabric)

            prompt_parts = [
                MODEL_MODULES.get(model_type, MODEL_MODULES["indian_young"]),
                garment_desc,
                EMBROIDERY_MODULES.get(fabric_family, EMBROIDERY_MODULES["default"]),
                POSE_MODULES.get(pose, POSE_MODULES["standing_front"]),
                BACKGROUND_MODULES.get(background, BACKGROUND_MODULES["minimal_grey"]),
                LIGHTING_MODULES.get(tier, LIGHTING_MODULES["commerce"]),
            ]

            # Combination-specific override
            override_key = (category, fabric_family, background)
            if override_key in COMBINATION_OVERRIDES:
                prompt_parts.append(COMBINATION_OVERRIDES[override_key])

            cat_neg = CATEGORY_NEGATIVE.get(category, "")
            fab_neg = FABRIC_NEGATIVE.get(fabric_family, FABRIC_NEGATIVE["default"])
            negative = f"{NEGATIVE_BASE}, {cat_neg}, {fab_neg}"

            final_prompt = ", ".join(filter(None, [p.strip() for p in prompt_parts]))

            logger.info(f"Prompt built: {category}/{fabric}/{pose}/{background}/{tier}")

            return {
                "prompt": final_prompt,
                "negative_prompt": negative,
            }

        except Exception as e:
            logger.error(f"Prompt building failed: {e}")
            return {
                "prompt": "Professional ethnic Indian fashion photography, high quality",
                "negative_prompt": NEGATIVE_BASE,
            }

    def _get_fabric_family(self, fabric: str) -> str:
        silk_family = [
            "silk", "katan_silk", "dola_silk", "modal_silk",
            "mul_chanderi", "chanderi", "banarasi", "raw_silk",
            "kitkat_silk", "banglori_silk", "gajji_silk", "art_silk",
            "satin", "jacquard", "brocade",
        ]
        georgette_family = ["georgette", "fox_georgette", "heavy_georgette", "russian_silk"]
        chiffon_family = ["chiffon", "organza", "tissue", "crepe", "satin_crepe", "soft_net"]
        cotton_family = [
            "cotton", "cotton_flex", "rayon", "viscose", "linen",
            "khadi", "cambric", "slub_cotton", "jaipuri_cotton",
        ]
        velvet_family = ["velvet", "crush_velvet", "velvet_silk"]
        net_family = ["net", "butterfly_net", "lycra_net"]

        if fabric == "mul_chanderi":
            return "mul_chanderi"
        if fabric in silk_family:
            return "silk"
        if fabric in georgette_family:
            return "georgette"
        if fabric in chiffon_family:
            return "chiffon"
        if fabric in cotton_family:
            return "cotton"
        if fabric in velvet_family:
            return "velvet"
        if fabric in net_family:
            return "net"
        return "default"

    def _get_garment_desc(self, category: str, fabric: str) -> str:
        fabric_family = self._get_fabric_family(fabric)
        cat_module = GARMENT_MODULES.get(category, {})
        return cat_module.get(fabric_family, cat_module.get("default", "ethnic Indian garment"))

    def test_build(self) -> None:
        combos = [
            ("kurti", "mul_chanderi", "hands_joined", "baroque_palace", "indian_young", "editorial"),
            ("saree", "silk", "standing_front", "marble_floor", "indian_mature", "professional"),
            ("lehenga", "velvet", "dupatta_spread", "royal_durbar", "indian_bridal", "editorial"),
            ("anarkali", "georgette", "arms_open", "palace_interior", "indian_young", "professional"),
            ("sherwani", "silk", "sherwani_pose", "royal_durbar", "indian_groom", "editorial"),
        ]
        for combo in combos:
            result = self.build(*combo)
            print(f"\nCombo: {combo[0]}/{combo[1]}/{combo[4]}")
            print(f"Prompt length: {len(result['prompt'])} chars")
            print(f"Prompt preview: {result['prompt'][:100]}...")
            print(f"Negative length: {len(result['negative_prompt'])} chars")


prompt_builder = PromptBuilder()
