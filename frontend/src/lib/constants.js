export const TIER_LABEL = { primary: 'Primary', secondary: 'Secondary', tertiary: 'Tertiary' }

export const GOALS = {
  primary: ['Daily revision', 'Homework help', 'Common Entrance prep', 'Reading & spelling practice', 'Class test prep'],
  secondary: ['WAEC / NECO prep', 'JAMB UTME prep', 'BECE (Junior WAEC) prep', 'Daily revision', 'Assignment help', 'Class test prep'],
  tertiary: ['Semester exam prep', 'Assignment help', 'Daily revision', 'Test / CA prep', 'Project & research help', 'Improve my CGPA'],
}

// Must match the keys the backend maps to prompt guidance (backend/app/prompts.py).
export const STUDY_STYLES = [
  { label: 'Simple explanations', hint: 'Plain language first, big words later' },
  { label: 'Step-by-step examples', hint: 'Worked solutions I can follow' },
  { label: 'Practice quizzes', hint: 'Test me so it sticks' },
  { label: 'Summaries & key points', hint: 'Short notes I can revise fast' },
  { label: 'Real-life examples', hint: 'Show me where it applies in Nigeria' },
]

export const SSS_TRACKS = [
  { name: 'Science', hint: 'Physics, Chemistry, Biology, Further Maths' },
  { name: 'Commercial', hint: 'Accounting, Commerce, Economics' },
  { name: 'Arts', hint: 'Literature, Government, History, CRS/IRS' },
]

export const INSTITUTION_TYPES = ['University', 'Polytechnic', 'College of Education']

export const SEMESTERS = ['First', 'Second']

// Which tertiary levels apply to which institution type.
export function levelsFor(institutionType, allLevels) {
  if (institutionType === 'Polytechnic') return allLevels.filter((l) => /^H?ND/.test(l))
  if (institutionType === 'College of Education') return allLevels.filter((l) => l.startsWith('NCE'))
  return allLevels.filter((l) => /^\d/.test(l))
}

export const BOOK_KINDS = {
  textbook: 'Textbook',
  past_questions: 'Past questions',
  study_guide: 'Study guide',
  literature: 'Literature',
}

export function describeProfile(profile) {
  if (!profile?.tier) return 'Profile not set up'
  if (profile.tier === 'primary') return `Primary · ${profile.class_level}`
  if (profile.tier === 'secondary')
    return [profile.class_level, profile.track && `${profile.track} track`].filter(Boolean).join(' · ')
  return [profile.department, profile.class_level, profile.semester && `${profile.semester} semester`]
    .filter(Boolean)
    .join(' · ')
}
