"""Seeds the Nigerian curriculum, a starter e-library and a demo student on first run."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .deps import hash_password
from .models import Group, LibraryBook, Profile, Subject, Tier, User

PRIMARY_LEVELS = [f"Basic {n}" for n in range(1, 7)]
JSS_LEVELS = ["JSS 1", "JSS 2", "JSS 3"]
SSS_LEVELS = ["SSS 1", "SSS 2", "SSS 3"]
TERTIARY_LEVELS = [
    "100L", "200L", "300L", "400L", "500L", "600L",
    "ND 1", "ND 2", "HND 1", "HND 2", "NCE 1", "NCE 2", "NCE 3",
]

PRIMARY_SUBJECTS = [
    ("Mathematics", "Number work, basic operations, fractions, measurement, shapes and everyday problem solving."),
    ("English Studies", "Reading, phonics, grammar, comprehension, composition and spoken English."),
    ("Basic Science and Technology", "Living and non-living things, the human body, the environment, simple machines, ICT and health education."),
    ("National Values Education", "Civic education, social studies and security education."),
    ("Pre-Vocational Studies", "Introductory agriculture and home economics."),
    ("Nigerian Language (Hausa, Igbo or Yoruba)", "Reading, writing, oral literature and culture in a Nigerian language."),
    ("Quantitative Reasoning", "Number patterns, sequences and logical problem solving with figures."),
    ("Verbal Reasoning", "Word patterns, analogies, vocabulary and logical thinking with words."),
    ("Cultural and Creative Arts", "Drawing, craft, music, drama and Nigerian cultural heritage."),
    ("Christian Religious Studies", "Bible stories, moral lessons and Christian living."),
    ("Islamic Studies", "Qur'an, Hadith, Tawhid and moral teachings of Islam."),
    ("Physical and Health Education", "Games, athletics, personal hygiene and safety."),
]

JSS_SUBJECTS = [
    ("Mathematics", "Number and numeration, algebra, geometry, mensuration and statistics for BECE."),
    ("English Studies", "Grammar, comprehension, summary, composition, oracy and literature."),
    ("Basic Science", "Living things, matter, energy, the environment and human health."),
    ("Basic Technology", "Materials, tools, technical drawing, simple machines and safety."),
    ("Social Studies", "Family, culture, social issues, national unity and the Nigerian environment."),
    ("Civic Education", "Citizenship, rights and duties, the constitution, democracy and national values."),
    ("Business Studies", "Office practice, commerce, book keeping, keyboarding and consumer education."),
    ("Agricultural Science", "Crop and animal production, soil, farm tools and agricultural economics."),
    ("Home Economics", "Food and nutrition, clothing, home management and family living."),
    ("Computer Studies (ICT)", "Computer basics, hardware and software, the internet and simple programming ideas."),
    ("Physical and Health Education", "Sports skills, fitness, first aid and personal health."),
    ("Cultural and Creative Arts", "Fine art, music, drama and Nigerian crafts."),
    ("History", "Early Nigerian peoples, kingdoms and empires, colonial rule and independence."),
    ("French", "Basic French vocabulary, grammar, conversation and comprehension."),
    ("Nigerian Language (Hausa, Igbo or Yoruba)", "Grammar, composition, literature and culture."),
    ("Christian Religious Studies", "Old and New Testament themes and Christian ethics."),
    ("Islamic Studies", "Qur'an, Hadith, Fiqh, Sirah and Islamic morals."),
]

SSS_GROUPS = {
    ("Senior Secondary Core", "core"): [
        ("English Language", "Comprehension, summary, lexis and structure, essay writing and oral English for WAEC/NECO/JAMB."),
        ("General Mathematics", "Number and numeration, algebra, geometry, trigonometry, calculus basics, statistics and probability."),
        ("Civic Education", "Citizenship, governance, human rights, national values and emerging issues."),
        ("Data Processing", "Data and information, databases, spreadsheets, networking and computer maintenance (trade subject)."),
    ],
    ("Science", "track"): [
        ("Physics", "Mechanics, heat, waves, light, electricity, magnetism and modern physics."),
        ("Chemistry", "Atomic structure, bonding, stoichiometry, energetics, equilibria, organic and industrial chemistry."),
        ("Biology", "Cells, classification, nutrition, transport, reproduction, genetics, ecology and evolution."),
        ("Further Mathematics", "Pure mathematics, vectors and mechanics, statistics and probability beyond general maths."),
        ("Agricultural Science", "Agro-ecology, crop and animal science, agricultural engineering and economics."),
        ("Geography", "Physical, human and regional geography of Nigeria and Africa, map reading and GIS."),
        ("Technical Drawing", "Plane and solid geometry, orthographic and isometric projection, building and mechanical drawing."),
        ("Computer Studies", "Computer systems, logic circuits, algorithms, programming and data communication."),
    ],
    ("Commercial", "track"): [
        ("Financial Accounting", "Double entry, final accounts, partnership, company and public sector accounts."),
        ("Commerce", "Trade, aids to trade, business units, marketing and business law."),
        ("Economics", "Demand and supply, production, market structures, national income, money and banking, public finance."),
        ("Office Practice", "Office organisation, procedures, records management and communication."),
        ("Insurance", "Principles, classes of insurance, underwriting and claims."),
        ("Marketing", "Marketing concepts, consumer behaviour, pricing, promotion and distribution (trade subject)."),
        ("Book Keeping", "Source documents, subsidiary books, ledger, trial balance and simple final accounts."),
    ],
    ("Arts", "track"): [
        ("Literature-in-English", "Prose, drama and poetry: African and non-African set texts, literary appreciation."),
        ("Government", "Political concepts, systems of government, Nigerian constitutional development and international relations."),
        ("History", "Nigerian and African history from the earliest times to the present."),
        ("Christian Religious Studies", "Themes from the Old and New Testaments and their application."),
        ("Islamic Studies", "Qur'an, Hadith, Tawhid, Fiqh and Islamic history and civilisation."),
        ("Economics", "Demand and supply, production, market structures, national income, money and banking, public finance."),
        ("Geography", "Physical, human and regional geography of Nigeria and Africa, and map reading."),
        ("Nigerian Language (Hausa, Igbo or Yoruba)", "Language, literature, culture and translation."),
        ("French", "Comprehension, grammar, composition and oral French."),
        ("Visual Arts", "Drawing, painting, art history and appreciation."),
    ],
}

# Tertiary: (department, faculty) -> [(code, title)]. Level and semester are derived from the code
# (CSC 301 -> 300L, odd last digit -> First semester). Codes follow common NUC CCMAS patterns and
# vary between institutions.
TERTIARY = {
    ("General Studies (GST)", "", "core"): [
        ("GST 111", "Communication in English"),
        ("GST 112", "Nigerian Peoples and Culture"),
        ("GST 212", "Philosophy, Logic and Human Existence"),
        ("ENT 211", "Entrepreneurship and Innovation"),
        ("GST 312", "Peace and Conflict Resolution"),
        ("ENT 312", "Venture Creation"),
    ],
    ("Computer Science", "Faculty of Computing", "department"): [
        ("COS 101", "Introduction to Computing Sciences"),
        ("COS 102", "Problem Solving"),
        ("MTH 101", "Elementary Mathematics I (Algebra and Trigonometry)"),
        ("MTH 102", "Elementary Mathematics II (Calculus)"),
        ("PHY 101", "General Physics I (Mechanics)"),
        ("STA 111", "Descriptive Statistics"),
        ("COS 201", "Computer Programming I"),
        ("COS 202", "Computer Programming II"),
        ("CSC 203", "Discrete Structures"),
        ("CSC 205", "Digital Logic Design"),
        ("CSC 208", "Computer Architecture and Organisation"),
        ("CSC 301", "Data Structures"),
        ("CSC 303", "Database Systems"),
        ("CSC 308", "Operating Systems"),
        ("CSC 309", "Artificial Intelligence"),
        ("CSC 312", "Software Engineering"),
        ("CSC 401", "Algorithms and Complexity Analysis"),
        ("CSC 403", "Computer Networks and Data Communication"),
        ("CSC 404", "Cyber Security"),
    ],
    ("Electrical and Electronic Engineering", "Faculty of Engineering", "department"): [
        ("GET 101", "Engineer in Society"),
        ("GET 102", "Engineering Graphics and Solid Modelling"),
        ("MTH 101", "Elementary Mathematics I (Algebra and Trigonometry)"),
        ("PHY 101", "General Physics I (Mechanics)"),
        ("CHM 101", "General Chemistry I"),
        ("PHY 102", "General Physics II (Electricity and Magnetism)"),
        ("GET 201", "Applied Electricity I"),
        ("GET 209", "Engineering Mathematics I"),
        ("GET 210", "Engineering Mathematics II"),
        ("GET 211", "Computer Programming for Engineers"),
        ("EEE 301", "Circuit Theory"),
        ("EEE 303", "Electromagnetic Fields and Waves"),
        ("EEE 305", "Analogue Electronic Circuits"),
        ("EEE 306", "Digital Electronics"),
        ("EEE 308", "Electrical Machines"),
        ("EEE 401", "Control Systems Engineering"),
        ("EEE 403", "Communication Principles"),
        ("EEE 501", "Power Systems Engineering"),
        ("EEE 503", "Digital Signal Processing"),
    ],
    ("Mechanical Engineering", "Faculty of Engineering", "department"): [
        ("GET 101", "Engineer in Society"),
        ("GET 102", "Engineering Graphics and Solid Modelling"),
        ("MTH 101", "Elementary Mathematics I (Algebra and Trigonometry)"),
        ("PHY 101", "General Physics I (Mechanics)"),
        ("GET 205", "Fundamentals of Fluid Mechanics"),
        ("GET 207", "Applied Mechanics"),
        ("GET 208", "Strength of Materials"),
        ("GET 209", "Engineering Mathematics I"),
        ("MEE 301", "Engineering Thermodynamics"),
        ("MEE 303", "Mechanics of Machines"),
        ("MEE 306", "Manufacturing Technology"),
        ("MEE 401", "Heat and Mass Transfer"),
        ("MEE 403", "Machine Design"),
        ("MEE 501", "Refrigeration and Air Conditioning"),
    ],
    ("Civil Engineering", "Faculty of Engineering", "department"): [
        ("GET 101", "Engineer in Society"),
        ("GET 102", "Engineering Graphics and Solid Modelling"),
        ("MTH 101", "Elementary Mathematics I (Algebra and Trigonometry)"),
        ("PHY 101", "General Physics I (Mechanics)"),
        ("GET 207", "Applied Mechanics"),
        ("GET 208", "Strength of Materials"),
        ("GET 209", "Engineering Mathematics I"),
        ("CVE 301", "Structural Analysis"),
        ("CVE 303", "Soil Mechanics"),
        ("CVE 305", "Hydraulics and Hydrology"),
        ("CVE 306", "Engineering Surveying"),
        ("CVE 401", "Design of Reinforced Concrete Structures"),
        ("CVE 403", "Highway and Transportation Engineering"),
        ("CVE 501", "Water Resources and Environmental Engineering"),
    ],
    ("Medicine and Surgery", "College of Medicine", "department"): [
        ("BIO 101", "General Biology I"),
        ("CHM 101", "General Chemistry I"),
        ("PHY 101", "General Physics I (Mechanics)"),
        ("CHM 102", "General Chemistry II (Organic Chemistry)"),
        ("ANA 201", "Gross Anatomy"),
        ("PHS 201", "Human Physiology"),
        ("BCH 201", "Medical Biochemistry"),
        ("ANA 204", "Histology and Embryology"),
        ("PHA 301", "Pharmacology and Therapeutics"),
        ("PAT 301", "General Pathology"),
        ("MMB 302", "Medical Microbiology and Parasitology"),
        ("CMH 401", "Community Health and Epidemiology"),
        ("MED 501", "Internal Medicine"),
        ("SUR 501", "Surgery"),
        ("PAE 502", "Paediatrics"),
        ("OBG 502", "Obstetrics and Gynaecology"),
    ],
    ("Law", "Faculty of Law", "department"): [
        ("LAW 101", "Legal Methods I"),
        ("LAW 102", "Legal Methods II"),
        ("LAW 201", "Nigerian Legal System"),
        ("LAW 203", "Constitutional Law"),
        ("LAW 205", "Law of Contract"),
        ("LAW 301", "Criminal Law"),
        ("LAW 303", "Law of Torts"),
        ("LAW 305", "Commercial Law"),
        ("LAW 401", "Land Law"),
        ("LAW 403", "Equity and Trusts"),
        ("LAW 405", "Law of Evidence"),
        ("LAW 501", "Jurisprudence and Legal Theory"),
        ("LAW 503", "Company Law"),
    ],
    ("Accounting", "Faculty of Management Sciences", "department"): [
        ("ACC 101", "Principles of Accounting I"),
        ("ACC 102", "Principles of Accounting II"),
        ("ECO 101", "Principles of Economics I"),
        ("BUS 101", "Introduction to Business"),
        ("ACC 201", "Financial Accounting I"),
        ("ACC 203", "Cost Accounting"),
        ("ACC 206", "Business Law"),
        ("ACC 301", "Financial Reporting"),
        ("ACC 303", "Taxation"),
        ("ACC 306", "Auditing and Assurance"),
        ("ACC 401", "Advanced Financial Accounting"),
        ("ACC 403", "Management Accounting"),
        ("ACC 406", "Public Sector Accounting and Finance"),
    ],
    ("Business Administration", "Faculty of Management Sciences", "department"): [
        ("BUS 101", "Introduction to Business"),
        ("BUS 102", "Principles of Management"),
        ("ECO 101", "Principles of Economics I"),
        ("ACC 101", "Principles of Accounting I"),
        ("BUS 201", "Organisational Behaviour"),
        ("BUS 203", "Business Statistics"),
        ("BUS 206", "Principles of Marketing"),
        ("BUS 301", "Human Resource Management"),
        ("BUS 303", "Financial Management"),
        ("BUS 306", "Production and Operations Management"),
        ("BUS 401", "Business Policy and Strategy"),
        ("BUS 404", "International Business"),
    ],
    ("Economics", "Faculty of Social Sciences", "department"): [
        ("ECO 101", "Principles of Economics I (Microeconomics)"),
        ("ECO 102", "Principles of Economics II (Macroeconomics)"),
        ("ECO 103", "Introductory Mathematics for Economists"),
        ("ECO 201", "Microeconomic Theory I"),
        ("ECO 202", "Macroeconomic Theory I"),
        ("ECO 205", "Structure of the Nigerian Economy"),
        ("ECO 301", "Intermediate Microeconomics"),
        ("ECO 304", "Introductory Econometrics"),
        ("ECO 305", "Public Sector Economics"),
        ("ECO 401", "Development Economics"),
        ("ECO 404", "Monetary Economics"),
    ],
    ("Mass Communication", "Faculty of Communication and Media Studies", "department"): [
        ("MAC 101", "Introduction to Mass Communication"),
        ("MAC 102", "History of the Nigerian Mass Media"),
        ("MAC 103", "Writing for the Mass Media"),
        ("MAC 201", "News Writing and Reporting"),
        ("MAC 203", "Theories of Mass Communication"),
        ("MAC 206", "Introduction to Broadcasting"),
        ("MAC 301", "Media Law and Ethics"),
        ("MAC 303", "Principles of Public Relations"),
        ("MAC 306", "Principles of Advertising"),
        ("MAC 401", "Communication Research Methods"),
        ("MAC 404", "Development Communication"),
    ],
}

# (title, author, kind, tier, level, subject, description)
BOOKS = [
    ("New Method Mathematics for Primary Schools", "Study guide listing", "textbook", "primary", "Basic 1–6", "Mathematics",
     "Graded number work, fractions, measurement and word problems following the NERDC primary curriculum."),
    ("Macmillan Brighter Grammar", "C. E. Eckersley, Margaret Macaulay", "textbook", "primary", "Basic 4–6", "English Studies",
     "A classic step-by-step English grammar course widely used in Nigerian primary and junior secondary schools."),
    ("Basic Science and Technology for Primary Schools", "NERDC-aligned series", "textbook", "primary", "Basic 1–6", "Basic Science and Technology",
     "Living things, the environment, simple machines, ICT and health topics for the primary BST curriculum."),
    ("Common Entrance Past Questions (Mathematics, English, Quantitative & Verbal)", "National Common Entrance practice", "past_questions", "primary", "Basic 5–6", "Quantitative Reasoning",
     "Practice papers for the National Common Entrance Examination into Federal Unity Colleges."),
    ("New General Mathematics for Junior Secondary Schools 1–3", "M. F. Macrae et al.", "textbook", "secondary", "JSS 1–3", "Mathematics",
     "The standard JSS mathematics course covering number, algebra, geometry and statistics for BECE."),
    ("BECE (Junior WAEC/NECO) Past Questions", "Past examination papers", "past_questions", "secondary", "JSS 3", "Mathematics",
     "Past Basic Education Certificate Examination questions across core JSS subjects."),
    ("New General Mathematics for Senior Secondary Schools 1–3", "M. F. Macrae et al.", "textbook", "secondary", "SSS 1–3", "General Mathematics",
     "Comprehensive SSS mathematics text aligned to the WAEC/NECO syllabus with worked examples and exercises."),
    ("New School Physics for Senior Secondary Schools", "M. W. Anyakoha", "textbook", "secondary", "SSS 1–3", "Physics",
     "Mechanics, heat, waves, optics, electricity and modern physics for WAEC, NECO and UTME."),
    ("New School Chemistry for Senior Secondary Schools", "Osei Yaw Ababio", "textbook", "secondary", "SSS 1–3", "Chemistry",
     "The best-known SSS chemistry text: physical, inorganic and organic chemistry with practical guidance."),
    ("Modern Biology for Senior Secondary Schools", "Sarojini T. Ramalingam", "textbook", "secondary", "SSS 1–3", "Biology",
     "Detailed, illustrated coverage of the SSS biology syllabus from cell biology to ecology and genetics."),
    ("Essential Economics for Senior Secondary Schools", "C. E. Ande", "textbook", "secondary", "SSS 1–3", "Economics",
     "Clear notes and revision questions on the WAEC/NECO economics syllabus."),
    ("Essential Government for Senior Secondary Schools", "C. C. Dibie", "textbook", "secondary", "SSS 1–3", "Government",
     "Political concepts, Nigerian constitutional development and international organisations."),
    ("Essential Financial Accounting for Senior Secondary Schools", "Femi Longe, R. A. Kazeem", "textbook", "secondary", "SSS 1–3", "Financial Accounting",
     "Step-by-step financial accounting for SSCE and UTME candidates."),
    ("Things Fall Apart", "Chinua Achebe", "literature", "secondary", "SSS 1–3", "Literature-in-English",
     "Achebe's 1958 novel of Okonkwo and the coming of colonial rule to Umuofia; a cornerstone of African literature."),
    ("The Lion and the Jewel", "Wole Soyinka", "literature", "secondary", "SSS 1–3", "Literature-in-English",
     "Soyinka's comedy of tradition and modernity in the village of Ilujinle; a frequent WAEC/NECO drama text."),
    ("WAEC SSCE Mathematics Past Questions and Answers", "Past examination papers", "past_questions", "secondary", "SSS 3", "General Mathematics",
     "Objective and theory past questions for WASSCE General Mathematics."),
    ("JAMB UTME Use of English Past Questions", "Past examination papers", "past_questions", "secondary", "SSS 3", "English Language",
     "Comprehension, lexis and structure and oral forms questions from past UTME papers."),
    ("JAMB UTME Syllabus and Brochure Guide", "Study guide listing", "study_guide", "secondary", "SSS 3", "English Language",
     "How UTME subject combinations work and what each subject syllabus expects."),
    ("Engineering Mathematics", "K. A. Stroud, Dexter J. Booth", "textbook", "tertiary", "100L–200L", "Engineering Mathematics",
     "Programmed-learning text covering algebra, calculus, vectors and differential equations for engineers."),
    ("Introduction to Algorithms", "T. H. Cormen, C. E. Leiserson, R. L. Rivest, C. Stein", "textbook", "tertiary", "300L–400L", "Computer Science",
     "The standard reference on algorithm design and analysis."),
    ("The Nigerian Legal System", "A. O. Obilade", "textbook", "tertiary", "200L", "Law",
     "Sources of Nigerian law, the courts, legal history and the legal profession."),
    ("Frank Wood's Business Accounting 1", "Frank Wood, Alan Sangster", "textbook", "tertiary", "100L–200L", "Accounting",
     "Foundational financial accounting from double entry to final accounts."),
    ("Guyton and Hall Textbook of Medical Physiology", "John E. Hall", "textbook", "tertiary", "200L–300L", "Medicine and Surgery",
     "Comprehensive human physiology text used in preclinical medical training."),
    ("Introduction to Mass Communication: Media Literacy and Culture", "Stanley J. Baran", "textbook", "tertiary", "100L", "Mass Communication",
     "Survey of mass media industries, effects and media literacy."),
    ("GST 111 Communication in English: Study Guide", "Study guide listing", "study_guide", "tertiary", "100L", "General Studies",
     "Study skills, grammar, comprehension, essay and report writing for the compulsory Use of English course."),
]


def _course_meta(code: str) -> tuple[str, str]:
    digits = "".join(ch for ch in code if ch.isdigit())
    if len(digits) < 3:
        return "", ""
    return f"{digits[0]}00L", "First" if int(digits[-1]) % 2 else "Second"


def seed(db: Session) -> None:
    if db.scalar(select(func.count()).select_from(Tier)) == 0:
        _seed_curriculum(db)
    if db.scalar(select(func.count()).select_from(LibraryBook)) == 0:
        for title, author, kind, tier, level, subject, description in BOOKS:
            db.add(LibraryBook(title=title, author=author, kind=kind, tier=tier, level=level,
                               subject=subject, description=description))
    if db.scalar(select(func.count()).select_from(User)) == 0:
        demo = User(username="demo", email="demo@studybuddy.ng", full_name="Demo Student",
                    password_hash=hash_password("demo1234"))
        demo.profile = Profile(tier="secondary", class_level="SSS 2", track="Science",
                               goals=["WAEC / NECO prep", "JAMB UTME prep"],
                               study_styles=["Step-by-step examples", "Practice quizzes"], onboarded=True)
        db.add(demo)
    db.commit()


def _seed_curriculum(db: Session) -> None:
    primary = Tier(key="primary", name="Primary School", sort=1, levels=PRIMARY_LEVELS,
                   description="Basic 1–6, following the NERDC Basic Education Curriculum.")
    secondary = Tier(key="secondary", name="Secondary School", sort=2, levels=JSS_LEVELS + SSS_LEVELS,
                     description="JSS 1–3 (BECE) and SSS 1–3 (WAEC, NECO, JAMB UTME).")
    tertiary = Tier(key="tertiary", name="Tertiary Institution", sort=3, levels=TERTIARY_LEVELS,
                    description="Universities, Polytechnics and Colleges of Education.")

    core = Group(name="Primary Core Subjects", kind="stage", levels=PRIMARY_LEVELS, sort=1)
    core.subjects = [Subject(name=n, description=d) for n, d in PRIMARY_SUBJECTS]
    primary.groups.append(core)

    jss = Group(name="Junior Secondary (JSS)", kind="stage", levels=JSS_LEVELS, sort=1)
    jss.subjects = [Subject(name=n, description=d) for n, d in JSS_SUBJECTS]
    secondary.groups.append(jss)
    for order, ((name, kind), subjects) in enumerate(SSS_GROUPS.items(), start=2):
        group = Group(name=name, kind=kind, levels=SSS_LEVELS, sort=order)
        group.subjects = [Subject(name=n, description=d) for n, d in subjects]
        secondary.groups.append(group)

    for order, ((name, faculty, kind), courses) in enumerate(TERTIARY.items(), start=1):
        group = Group(name=name, kind=kind, faculty=faculty, sort=order,
                      levels=sorted({_course_meta(code)[0] for code, _ in courses}))
        for code, title in courses:
            level, semester = _course_meta(code)
            group.subjects.append(Subject(name=title, code=code, level=level, semester=semester))
        tertiary.groups.append(group)

    db.add_all([primary, secondary, tertiary])
