// Pre-written stand-ins for AI output in the preview build. Real lessons, guides and answers come
// from Groq in the full app; these exist so every screen can be explored without a backend.

const TOPICS = {
  Physics: [
    ['Measurement and units', 'Fundamental and derived quantities, SI units, measuring instruments and errors.'],
    ['Motion', 'Types of motion, speed, velocity, acceleration and the equations of uniformly accelerated motion.'],
    ['Scalars and vectors', 'Resolving and adding vectors, resultant and equilibrant forces.'],
    ["Newton's laws of motion", 'Inertia, force, momentum, impulse and conservation of linear momentum.'],
    ['Work, energy and power', 'Forms of energy, conservation of energy, efficiency and power ratings.'],
    ['Heat energy', 'Temperature scales, thermal expansion, specific heat capacity and latent heat.'],
    ['Waves', 'Wave properties, the wave equation, reflection, refraction, diffraction and interference.'],
    ['Light', 'Plane and curved mirrors, refraction through lenses, the eye and optical instruments.'],
    ['Current electricity', "Ohm's law, resistors in series and parallel, electrical energy and power."],
    ['Electromagnetism', 'Magnetic fields, electromagnetic induction, transformers and power transmission.'],
    ['Atomic and nuclear physics', 'Models of the atom, radioactivity, half-life and nuclear energy.'],
  ],
  Chemistry: [
    ['Particulate nature of matter', 'Atoms, molecules, ions and evidence for the kinetic theory.'],
    ['Atomic structure', 'Protons, neutrons, electrons, isotopes and electron configuration.'],
    ['Chemical bonding', 'Ionic, covalent, dative and metallic bonds; intermolecular forces.'],
    ['Stoichiometry and the mole concept', 'Moles, molar mass, empirical formulae and reacting masses.'],
    ['Acids, bases and salts', 'pH, neutralisation, titration and preparation of salts.'],
    ['Redox reactions', 'Oxidation numbers, oxidising and reducing agents, balancing redox equations.'],
    ['Electrolysis', "Electrolytes, Faraday's laws and industrial applications."],
    ['Rates of reaction', 'Factors affecting rate, collision theory and catalysts.'],
    ['Chemical equilibrium', "Reversible reactions, Le Chatelier's principle and the Haber process."],
    ['Organic chemistry: hydrocarbons', 'Alkanes, alkenes, alkynes, crude oil refining in Nigeria.'],
    ['Organic chemistry: functional groups', 'Alkanols, alkanoic acids, esters and their reactions.'],
  ],
  Biology: [
    ['Living things and their characteristics', 'Features that distinguish living from non-living things.'],
    ['The cell', 'Cell structure, organelles and the differences between plant and animal cells.'],
    ['Classification of living things', 'Kingdoms, taxonomy and binomial nomenclature.'],
    ['Photosynthesis', 'How green plants make food, the light and dark stages, and limiting factors.'],
    ['Nutrition in animals', 'Food classes, balanced diet, the alimentary canal and digestion.'],
    ['Transport in plants and animals', 'Xylem, phloem, blood, the heart and circulation.'],
    ['Respiration', 'Aerobic and anaerobic respiration and respiratory structures.'],
    ['Excretion', 'The kidney, skin, lungs and excretion in plants.'],
    ['Reproduction', 'Asexual and sexual reproduction in plants and animals.'],
    ['Genetics and heredity', 'Mendel’s laws, monohybrid crosses and sex-linked traits.'],
    ['Ecology', 'Ecosystems, food chains, energy flow and Nigerian biomes.'],
  ],
  'General Mathematics': [
    ['Number bases', 'Conversion between bases and arithmetic in bases other than ten.'],
    ['Indices and logarithms', 'Laws of indices, logarithms and their applications.'],
    ['Quadratic equations', 'Solving by factorisation, completing the square and the formula.'],
    ['Simultaneous equations', 'Linear and linear-quadratic systems solved algebraically and graphically.'],
    ['Variation', 'Direct, inverse, joint and partial variation.'],
    ['Sequences and series', 'Arithmetic and geometric progressions, sums to n terms.'],
    ['Mensuration', 'Areas and volumes of plane shapes and solids.'],
    ['Trigonometry', 'Trigonometric ratios, angles of elevation and depression, bearings.'],
    ['Statistics', 'Mean, median, mode, frequency tables, histograms and ogives.'],
    ['Probability', 'Experimental and theoretical probability, combined events.'],
  ],
  'English Language': [
    ['Comprehension', 'Reading for main ideas, inference and vocabulary in context.'],
    ['Summary writing', 'Identifying key points and expressing them in clear sentences.'],
    ['Lexis and structure', 'Synonyms, antonyms, idioms and sentence completion.'],
    ['Concord', 'Subject–verb agreement and common Nigerian English errors.'],
    ['Essay writing: letters', 'Formal, semi-formal and informal letter formats.'],
    ['Essay writing: narrative and descriptive', 'Planning, paragraphing and vivid description.'],
    ['Argumentative and expository essays', 'Debates, speeches and articles.'],
    ['Oral English: vowels', 'Monophthongs and diphthongs with WAEC-style tests.'],
    ['Oral English: consonants', 'Consonant sounds, clusters and minimal pairs.'],
    ['Stress and intonation', 'Word stress, emphatic stress and rising and falling tunes.'],
  ],
}

export function topicsFor(subject) {
  const known = TOPICS[subject.name]
  if (known) return known.map(([title, description]) => ({ title, description }))
  const fromDescription = (subject.description || '')
    .replace(/\.$/, '')
    .split(/,| and /)
    .map((s) => s.trim())
    .filter((s) => s.length > 3)
  const base = fromDescription.length >= 3
    ? fromDescription.map((t) => t.charAt(0).toUpperCase() + t.slice(1))
    : [`Introduction to ${subject.name}`, 'Key terms and definitions', 'Core principles', 'Methods and techniques', 'Applications in Nigeria']
  return [...base, 'Revision and past questions'].map((title) => ({
    title,
    description: `Sample topic for ${subject.name}. The full app builds this syllabus with AI.`,
  }))
}

const MOTION = {
  title: 'Motion',
  overview:
    'Everything around you is either at rest or in motion: a danfo bus on Third Mainland Bridge, a mango falling from a tree, the blades of a ceiling fan. This lesson explains the types of motion and how physicists describe how fast and in what direction things move.',
  objectives: [
    'Name and give examples of the four types of motion',
    'Distinguish between distance and displacement, speed and velocity',
    'Calculate acceleration from changes in velocity',
    'Apply the equations of uniformly accelerated motion',
  ],
  sections: [
    {
      heading: 'Types of motion',
      content:
        '- **Translational (linear):** the whole body moves from one place to another, e.g. a car on the Lagos–Ibadan expressway.\n- **Rotational:** the body turns about a fixed axis, e.g. a ceiling fan or a grinding machine.\n- **Oscillatory (vibratory):** to-and-fro motion about a fixed point, e.g. a swinging pendulum or a plucked guitar string.\n- **Random:** irregular motion with no fixed pattern, e.g. smoke particles or a housefly.',
    },
    {
      heading: 'Distance, displacement, speed and velocity',
      content:
        '**Distance** is the total length of path covered (a scalar). **Displacement** is distance in a stated direction (a vector).\n\n**Speed** = distance ÷ time. **Velocity** = displacement ÷ time. Both are measured in metres per second (m/s).\n\n| Quantity | Type | SI unit |\n| --- | --- | --- |\n| Distance | Scalar | m |\n| Displacement | Vector | m |\n| Speed | Scalar | m/s |\n| Velocity | Vector | m/s |',
    },
    {
      heading: 'Acceleration',
      content:
        'Acceleration is the rate of change of velocity:\n\na = (v − u) ÷ t\n\nwhere u is the initial velocity, v is the final velocity and t is the time taken. Its unit is m/s². A negative acceleration is called **retardation** or **deceleration**.',
    },
    {
      heading: 'Equations of uniformly accelerated motion',
      content:
        '1. v = u + at\n2. s = ut + ½at²\n3. v² = u² + 2as\n4. s = ½(u + v)t\n\n**Worked example.** A keke starts from rest and reaches 12 m/s in 4 s. Find its acceleration and the distance covered.\n\n- u = 0, v = 12 m/s, t = 4 s\n- a = (12 − 0) ÷ 4 = **3 m/s²**\n- s = ½(0 + 12) × 4 = **24 m**',
    },
  ],
  key_concepts: [
    { term: 'Scalar quantity', definition: 'A quantity with magnitude only, such as distance or speed.' },
    { term: 'Vector quantity', definition: 'A quantity with both magnitude and direction, such as displacement or velocity.' },
    { term: 'Uniform velocity', definition: 'Equal displacements in equal intervals of time, however small.' },
    { term: 'Acceleration', definition: 'The rate of change of velocity with time, measured in m/s².' },
    { term: 'Retardation', definition: 'Negative acceleration: the body is slowing down.' },
  ],
  nigerian_examples: [
    {
      title: 'Danfo at a bus stop',
      explanation:
        'When a danfo pulls up at Ojuelegba, it decelerates from about 15 m/s to rest. If it stops in 5 s, its retardation is 15 ÷ 5 = 3 m/s².',
    },
    {
      title: 'Average speed on a journey',
      explanation:
        'Abuja to Kaduna is roughly 190 km. A bus that makes the trip in 2.5 hours has an average speed of 76 km/h, even though it sped up and slowed down many times.',
    },
  ],
  quiz: [
    { question: 'Which of these is an example of oscillatory motion?', options: ['A moving train', 'A swinging pendulum', 'A rotating ceiling fan', 'Smoke particles in air'], answer_index: 1, explanation: 'A pendulum moves to and fro about a fixed point.' },
    { question: 'Which quantity is a vector?', options: ['Speed', 'Distance', 'Displacement', 'Time'], answer_index: 2, explanation: 'Displacement has both magnitude and direction.' },
    { question: 'A car increases its velocity from 10 m/s to 30 m/s in 5 s. Its acceleration is', options: ['2 m/s²', '4 m/s²', '6 m/s²', '8 m/s²'], answer_index: 1, explanation: 'a = (30 − 10) ÷ 5 = 4 m/s².' },
    { question: 'The SI unit of acceleration is', options: ['m/s', 'm/s²', 'm²/s', 'N/m'], answer_index: 1, explanation: 'Acceleration is change in velocity (m/s) per second.' },
    { question: 'A body starts from rest and accelerates at 2 m/s² for 5 s. The distance covered is', options: ['10 m', '20 m', '25 m', '50 m'], answer_index: 2, explanation: 's = ut + ½at² = 0 + ½ × 2 × 25 = 25 m.' },
  ],
  summary:
    'Motion can be translational, rotational, oscillatory or random. Speed and distance are scalars; velocity and displacement are vectors. Acceleration is the rate of change of velocity, and the four equations of motion connect u, v, a, s and t for uniform acceleration.',
  exam_tips: [
    'Always list u, v, a, s and t before choosing an equation.',
    'Check units: convert km/h to m/s by dividing by 3.6.',
    'In WAEC theory questions, state the formula before substituting values.',
  ],
}

const PHOTOSYNTHESIS = {
  title: 'Photosynthesis',
  overview:
    'Photosynthesis is how green plants make their own food using light energy. The cassava, maize and yam that feed Nigeria all depend on it, and so does the oxygen we breathe.',
  objectives: [
    'Write the word and chemical equations for photosynthesis',
    'Describe the light and dark stages',
    'Explain how light, carbon dioxide and temperature limit the rate',
    'Describe simple experiments that show starch is produced',
  ],
  sections: [
    {
      heading: 'The equation',
      content:
        'Carbon dioxide + water → glucose + oxygen (in the presence of light and chlorophyll)\n\n6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂',
    },
    {
      heading: 'Where it happens',
      content:
        'Photosynthesis takes place in the **chloroplasts**, mostly in the palisade mesophyll cells of the leaf. Chlorophyll absorbs red and blue light and reflects green light, which is why leaves look green.',
    },
    {
      heading: 'Light and dark stages',
      content:
        '1. **Light stage (grana):** light energy splits water (photolysis), releasing oxygen and producing ATP and NADPH.\n2. **Dark stage (stroma):** ATP and NADPH are used to fix carbon dioxide into glucose. It does not need light directly.',
    },
    {
      heading: 'Limiting factors',
      content:
        'The rate of photosynthesis is limited by whichever factor is in shortest supply: **light intensity**, **carbon dioxide concentration**, **temperature** and **water**. In the harmattan, low humidity and dust reduce the rate.',
    },
  ],
  key_concepts: [
    { term: 'Chlorophyll', definition: 'The green pigment that absorbs light energy.' },
    { term: 'Photolysis', definition: 'The splitting of water by light energy during the light stage.' },
    { term: 'Stomata', definition: 'Pores on the leaf surface through which carbon dioxide enters and oxygen leaves.' },
    { term: 'Limiting factor', definition: 'The factor in shortest supply that controls the rate of a process.' },
  ],
  nigerian_examples: [
    { title: 'Cassava tubers', explanation: 'Glucose made in cassava leaves is converted to starch and stored in the tubers we process into garri and fufu.' },
    { title: 'Greenhouse tomatoes in Kano', explanation: 'Farmers raise yields by increasing light and carbon dioxide inside greenhouses.' },
  ],
  quiz: [
    { question: 'The gas released during photosynthesis is', options: ['Carbon dioxide', 'Nitrogen', 'Oxygen', 'Hydrogen'], answer_index: 2, explanation: 'Oxygen comes from the splitting of water in the light stage.' },
    { question: 'Which part of the cell contains chlorophyll?', options: ['Mitochondrion', 'Chloroplast', 'Nucleus', 'Vacuole'], answer_index: 1, explanation: 'Chlorophyll is found in the grana of chloroplasts.' },
    { question: 'Iodine solution is used to test a leaf for', options: ['Glucose', 'Protein', 'Starch', 'Fat'], answer_index: 2, explanation: 'Iodine turns blue-black in the presence of starch.' },
    { question: 'The dark stage takes place in the', options: ['Grana', 'Stroma', 'Cytoplasm', 'Cell wall'], answer_index: 1, explanation: 'Carbon fixation happens in the stroma.' },
    { question: 'Which is NOT a limiting factor of photosynthesis?', options: ['Light intensity', 'Carbon dioxide', 'Temperature', 'Oxygen concentration'], answer_index: 3, explanation: 'Oxygen is a product, not a raw material.' },
  ],
  summary:
    'Green plants use light energy, trapped by chlorophyll, to turn carbon dioxide and water into glucose and oxygen. The light stage splits water; the dark stage fixes carbon dioxide. Light, carbon dioxide and temperature limit the rate.',
  exam_tips: ['Learn the balanced equation exactly.', 'Destarch plants before starch-test experiments and explain why.', 'Draw and label a chloroplast.'],
}

const REAL_LESSONS = { motion: MOTION, photosynthesis: PHOTOSYNTHESIS }

export function lessonFor(topic, subject, level) {
  const real = REAL_LESSONS[topic.trim().toLowerCase()]
  if (real) return real
  return {
    title: topic,
    overview: `This preview shows how a lesson on ${topic} is laid out for ${level || 'your level'}. In the full app, Study Buddy writes this note with AI for ${subject.name}. Open “Motion” in Physics or “Photosynthesis” in Biology to see a complete sample lesson.`,
    objectives: [`Explain the main ideas of ${topic}`, 'Use the correct terms in exam answers', 'Solve or answer typical questions on this topic'],
    sections: [
      { heading: 'Introduction', content: `The lesson opens with what **${topic}** means and why it matters in ${subject.name}.` },
      { heading: 'Main ideas', content: '- Each key idea gets a short explanation\n- Definitions are in **bold**\n- Worked steps are numbered so you can follow them' },
      { heading: 'Worked example', content: '1. Read the question and list what is given\n2. Choose the right rule or formula\n3. Substitute and work it out\n4. State the answer with units' },
    ],
    key_concepts: [
      { term: 'Key concepts', definition: 'Terms you should be able to define in an exam appear here.' },
      { term: 'Definitions', definition: 'Each is written at your class level.' },
    ],
    nigerian_examples: [{ title: 'Everyday Nigeria', explanation: 'Examples are set in markets, farms, transport and homes you know.' }],
    quiz: [
      { question: 'Where in this lesson would you find terms to memorise?', options: ['Overview', 'Key concepts', 'Exam tips', 'Summary'], answer_index: 1, explanation: 'Key concepts lists the terms and their definitions.' },
      { question: 'How many questions does each lesson quiz have?', options: ['3', '4', '5', '10'], answer_index: 2, explanation: 'Every lesson ends with a five-question self-check.' },
    ],
    summary: `A short recap of ${topic} goes here so you can revise quickly.`,
    exam_tips: ['Practical tips for WAEC, NECO, JAMB or semester exams appear here.'],
  }
}

export function coursesFor(department, level) {
  const prefix = department.replace(/[^A-Za-z ]/g, '').split(' ').filter(Boolean).map((w) => w[0]).join('').slice(0, 3).toUpperCase().padEnd(3, 'X')
  const n = parseInt(level, 10) || 100
  const titles = ['Introduction to the Discipline', 'Foundations and Theory', 'Research Methods', 'Professional Practice', 'Applied Laboratory / Studio Work', 'Seminar and Case Studies', 'Ethics and Regulation in Nigeria', 'Field Work']
  return titles.map((t, i) => ({
    code: `${prefix} ${n + i + 1}`,
    name: `${department}: ${t}`,
    semester: i % 2 === 0 ? 'First' : 'Second',
    description: 'Sample course generated for the preview.',
  }))
}

export function guideFor(mode, title, author, subject, level) {
  const about = author ? `${title} by ${author}` : title
  if (mode === 'book_summary') {
    return `> Sample summary layout for the preview. In the full app this is written by AI for ${level || 'your level'}.\n\n## Overview\n\nA short introduction to *${about}*: what it covers and why it is studied${subject ? ` in ${subject}` : ''}.\n\n## Chapter-by-chapter summary\n\n1. **Opening chapters:** setting and main ideas\n2. **Middle chapters:** how the ideas develop\n3. **Closing chapters:** resolution and conclusions\n\n## Key themes\n\n- Theme one, with an example\n- Theme two, with an example\n\n## Likely exam questions\n\n1. Discuss one major theme in the text.\n2. Explain the significance of the title.\n\n## Study tips\n\n- Read actively and summarise each chapter in three lines.`
  }
  return `> Sample study guide layout for the preview. In the full app this is written by AI for ${level || 'your level'}.\n\n## Introduction\n\nWhat **${title}** is and where it appears in the syllabus${subject ? ` for ${subject}` : ''}.\n\n## Core concepts\n\n### Concept one\nA clear explanation with a definition.\n\n### Concept two\nA clear explanation with a definition.\n\n## Worked examples\n\n1. A question set in a Nigerian context\n2. The steps to solve it\n\n## Common mistakes to avoid\n\n- Mixing up similar terms\n- Leaving out units\n\n## Quick revision checklist\n\n- [ ] I can define the key terms\n- [ ] I can solve a typical question\n\n## Practice questions\n\n1. Define ${title}.\n2. Give two applications of ${title} in Nigeria.\n\n### Answer key\n\n1. See Core concepts.\n2. See Worked examples.`
}

const CHAT = [
  {
    match: /photosynth/i,
    reply:
      '## Photosynthesis in one minute\n\nGreen plants make glucose from **carbon dioxide** and **water** using light energy trapped by **chlorophyll**:\n\n6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂\n\n1. **Light stage** (grana): water is split, oxygen is released, ATP is made.\n2. **Dark stage** (stroma): carbon dioxide is fixed into glucose.\n\n**Quick check:** which gas would bubble out of a water plant placed in sunlight?',
  },
  {
    match: /quadratic|factori[sz]/i,
    reply:
      '## Solving a quadratic equation\n\nTake x² − 5x + 6 = 0.\n\n1. Find two numbers that **multiply to 6** and **add to −5**: −2 and −3.\n2. Factorise: (x − 2)(x − 3) = 0\n3. Set each bracket to zero: x = 2 or x = 3\n\nIf it will not factorise, use the formula:\n\nx = (−b ± √(b² − 4ac)) ÷ 2a\n\nWant a WAEC-style question to try?',
  },
  {
    match: /velocity|accelerat|motion|speed/i,
    reply:
      '## Speed, velocity and acceleration\n\n- **Speed** = distance ÷ time (scalar)\n- **Velocity** = displacement ÷ time (vector)\n- **Acceleration** = (v − u) ÷ t\n\n**Example:** a keke goes from rest to 12 m/s in 4 s.\n\na = (12 − 0) ÷ 4 = **3 m/s²**\n\nTell me which equation of motion is giving you trouble and we can practise it.',
  },
  {
    match: /balanc|equation.*chem|chemical equation/i,
    reply:
      '## Balancing chemical equations\n\nUse the **same number of each atom on both sides**.\n\nExample: H₂ + O₂ → H₂O\n\n1. Count atoms: left has 2 O, right has 1 O.\n2. Put 2 in front of H₂O: H₂ + O₂ → 2H₂O\n3. Now right has 4 H, so put 2 in front of H₂: **2H₂ + O₂ → 2H₂O**\n\nNever change the small subscript numbers, only the big coefficients in front.',
  },
  {
    match: /waec|neco|jamb|exam|past question/i,
    reply:
      '## A simple exam plan\n\n1. **List your weak topics** from past questions.\n2. **Study one topic per session** with the Learn section, then take its quiz.\n3. **Time yourself** on past papers every weekend.\n4. **Review mistakes** in your Jotter so you do not repeat them.\n\nWhich subject should we start with?',
  },
]

export function chatReply(question, subject) {
  const hit = CHAT.find((c) => c.match.test(question))
  if (hit) return hit.reply
  return `Here is how I would approach this${subject ? ` in ${subject}` : ''}:\n\n1. **Understand the question.** What exactly is being asked?\n2. **Recall the key idea** or formula that applies.\n3. **Work it through** step by step.\n4. **Check your answer** and its units.\n\n> This is the preview, so answers are pre-written. Try asking about photosynthesis, quadratic equations, acceleration, balancing chemical equations or exam preparation to see full sample answers.`
}

function firstSentence(text) {
  const m = text.match(/^(.+?[.!?])(\s|$)/)
  return (m ? m[1] : text).trim()
}

export function noteAi(action, content, selection, subject) {
  const lines = content.split('\n').map((l) => l.trim()).filter(Boolean)
  if (action === 'explain') {
    return `### ${selection}\n\n**In plain words:** “${selection}” is a key idea${subject ? ` in ${subject}` : ''}. In the full app, Study Buddy explains it at your class level.\n\n**Step by step**\n\n1. Say what it means in one sentence.\n2. Give a simple example.\n3. Link it to what you already know.\n\n**Everyday Nigerian example:** a familiar situation from the market, a farm or a bus ride that shows the idea at work.`
  }
  const headings = lines.filter((l) => l.startsWith('#')).map((l) => l.replace(/^#+\s*/, ''))
  const points = lines.filter((l) => !l.startsWith('#')).map((l) => firstSentence(l.replace(/^[-*\d.)\s]+/, ''))).filter((l) => l.length > 8)
  if (action === 'summarize') {
    const gist = headings[0] || points[0] || 'Your note'
    return `**Gist:** ${gist}.\n\n**Key points**\n\n${points.slice(0, 6).map((p) => `- ${p}`).join('\n') || '- Add a few more lines to your note for a fuller summary.'}\n\n> Sample summary built from your note in the preview. The full app writes this with AI.`
  }
  const terms = [...content.matchAll(/\*\*(.+?)\*\*/g)].map((m) => m[1])
  const subjects = [...new Set([...terms, ...headings])].slice(0, 5)
  const qs = (subjects.length ? subjects : points.slice(0, 5)).map((t, i) => `${i + 1}. Explain **${t}** in your own words.`)
  return `${qs.join('\n') || '1. Write more in your note to get quiz questions.'}\n\n### Answers\n\nCheck each answer against your note above.\n\n> Sample questions built from your note in the preview. The full app writes mixed objective and theory questions with AI.`
}
