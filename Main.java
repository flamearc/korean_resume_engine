import java.util.*;

class Resume {
    String candidateName;
    List<String> rawSkillList;
    Set<String> cleanedSkills;

    Resume(String candidateName, String skills) {
        this.candidateName = candidateName;
        this.rawSkillList = Arrays.asList(skills.split(","));
        this.cleanedSkills = new LinkedHashSet<>();
    }
}

class JobDescription {
    String company;
    String role;
    List<String> requiredSkills;

    JobDescription(String company, String role, String skills) {
        this.company = company;
        this.role = role;
        this.requiredSkills = Arrays.asList(skills.split(","));
    }
}

class SkillProcessor {

    private static final Map<String, String> aliases = new HashMap<>();

    static {

        aliases.put("python", "python");
        aliases.put("pyhton", "python");

        aliases.put("machinelearning", "machine_learning");
        aliases.put("machine learning", "machine_learning");
        aliases.put("ml", "machine_learning");

        aliases.put("deeplearning", "deep_learning");
        aliases.put("deep-learning", "deep_learning");
        aliases.put("deep learning", "deep_learning");

        aliases.put("tensorflow", "tensorflow");
        aliases.put("keras", "keras");
        aliases.put("nlp", "nlp");
        aliases.put("bert", "bert");

        aliases.put("sql", "sql");
        aliases.put("mysql", "mysql");
        aliases.put("postgresql", "postgresql");

        aliases.put("java", "java");
        aliases.put("spring boot", "spring_boot");
        aliases.put("microservices", "microservices");

        aliases.put("docker", "docker");
        aliases.put("kubernates", "kubernetes");
        aliases.put("kubernetes", "kubernetes");

        aliases.put("javascript", "javascript");
        aliases.put("javascrpit", "javascript");

        aliases.put("reacts", "react");
        aliases.put("reactjs", "react");
        aliases.put("react", "react");

        aliases.put("vue.js", "vue");
        aliases.put("typescript", "typescript");
        aliases.put("typescrpit", "typescript");

        aliases.put("node.js", "nodejs");
        aliases.put("nodejs", "nodejs");

        aliases.put("graphql", "graphql");
        aliases.put("redux", "redux");
        aliases.put("jest", "jest");

        aliases.put("html/css", "html_css");

        aliases.put("rest api", "rest_api");
        aliases.put("rest", "rest_api");

        aliases.put("aws", "aws");

        aliases.put("pandas", "pandas");
        aliases.put("numpy", "numpy");

        aliases.put("sklearn", "machine_learning");
        aliases.put("xgboost", "xgboost");

        aliases.put("feature engineering", "feature_engineering");

        aliases.put("tableau", "data_visualization");
        aliases.put("matplotlib", "data_visualization");
        aliases.put("power-bi", "data_visualization");

        aliases.put("r", "r");
        aliases.put("statistics", "statistics");
        aliases.put("regression", "regression");
        aliases.put("clustering", "clustering");
    }

    public static Set<String> normalize(List<String> rawSkills) {

        Set<String> normalized = new LinkedHashSet<>();

        for (String skill : rawSkills) {

            String cleaned = skill.trim().toLowerCase();

            if (aliases.containsKey(cleaned)) {
                normalized.add(aliases.get(cleaned));
            }
        }

        return normalized;
    }
}

class TFIDFEngine {

    public static Map<String, Integer> calculateDocumentFrequency(
            List<Resume> resumes,
            List<String> vocabulary
    ) {

        Map<String, Integer> frequencyMap = new HashMap<>();

        for (String word : vocabulary) {

            int count = 0;

            for (Resume resume : resumes) {

                if (resume.cleanedSkills.contains(word)) {
                    count++;
                }
            }

            frequencyMap.put(word, count);
        }

        return frequencyMap;
    }

    public static double[] generateTFIDFVector(
            Resume resume,
            List<String> vocabulary,
            Map<String, Integer> dfMap,
            int totalDocuments
    ) {

        double[] vector = new double[vocabulary.size()];

        int totalSkills = resume.cleanedSkills.size();

        for (int i = 0; i < vocabulary.size(); i++) {

            String skill = vocabulary.get(i);

            if (resume.cleanedSkills.contains(skill)) {

                double tf = 1.0 / totalSkills;

                double idf = Math.log((double) totalDocuments / dfMap.get(skill));

                vector[i] = tf * idf;
            }
        }

        return vector;
    }
}

class SimilarityUtil {

    public static double cosineSimilarity(double[] resumeVector, double[] jdVector) {

        double numerator = 0;
        double sumA = 0;
        double sumB = 0;

        for (int i = 0; i < resumeVector.length; i++) {

            numerator += resumeVector[i] * jdVector[i];

            sumA += resumeVector[i] * resumeVector[i];

            sumB += jdVector[i] * jdVector[i];
        }

        if (sumA == 0 || sumB == 0) {
            return 0;
        }

        return numerator / (Math.sqrt(sumA) * Math.sqrt(sumB));
    }
}

public class Main {

    public static void main(String[] args) {

        List<Resume> resumes = prepareResumeDataset();

        List<JobDescription> jobs = prepareJobDataset();

        for (Resume resume : resumes) {
            resume.cleanedSkills =
                    SkillProcessor.normalize(resume.rawSkillList);
        }

        TreeSet<String> vocabSet = new TreeSet<>();

        for (Resume resume : resumes) {
            vocabSet.addAll(resume.cleanedSkills);
        }

        List<String> vocabulary = new ArrayList<>(vocabSet);

        Map<String, Integer> dfMap =
                TFIDFEngine.calculateDocumentFrequency(resumes, vocabulary);

        Map<String, double[]> tfidfStorage = new HashMap<>();

        for (Resume resume : resumes) {

            double[] vector = TFIDFEngine.generateTFIDFVector(
                    resume,
                    vocabulary,
                    dfMap,
                    resumes.size()
            );

            tfidfStorage.put(resume.candidateName, vector);
        }

        int jdCounter = 1;

        for (JobDescription jd : jobs) {

            Set<String> normalizedJD =
                    SkillProcessor.normalize(jd.requiredSkills);

            double[] jdVector = new double[vocabulary.size()];

            for (int i = 0; i < vocabulary.size(); i++) {

                if (normalizedJD.contains(vocabulary.get(i))) {
                    jdVector[i] = 1;
                }
            }

            List<Map.Entry<String, Double>> ranking = new ArrayList<>();

            for (Resume resume : resumes) {

                double similarity = SimilarityUtil.cosineSimilarity(
                        tfidfStorage.get(resume.candidateName),
                        jdVector
                );

                ranking.add(
                        new AbstractMap.SimpleEntry<>(
                                resume.candidateName,
                                similarity
                        )
                );
            }

            ranking.sort((a, b) -> {

                int scoreCompare =
                        Double.compare(b.getValue(), a.getValue());

                if (scoreCompare == 0) {
                    return a.getKey().compareTo(b.getKey());
                }

                return scoreCompare;
            });

            System.out.println(
                    "\nJD-" + jdCounter +
                    " | " + jd.company +
                    " | " + jd.role
            );

            for (int i = 0; i < 3; i++) {

                System.out.printf(
                        "%s (%.2f)\n",
                        ranking.get(i).getKey(),
                        ranking.get(i).getValue()
                );
            }

            jdCounter++;
        }
    }

    private static List<Resume> prepareResumeDataset() {

        List<Resume> list = new ArrayList<>();

        list.add(new Resume(
                "Arjun Sharma",
                "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"
        ));

        list.add(new Resume(
                "Priya Nair",
                "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"
        ));

        list.add(new Resume(
                "Rahul Gupta",
                "Java, Spring Boot, MySql, Microservices, Docker, kubernates"
        ));

        list.add(new Resume(
                "Sneha Patel",
                "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"
        ));

        list.add(new Resume(
                "Vikram Singh",
                "C++, Algoritms, Data Structure, competitive programming, python"
        ));

        list.add(new Resume(
                "Ananya Krishnan",
                "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"
        ));

        list.add(new Resume(
                "Karan Mehta",
                "Python, Sklearn, XGboost, feature engineering, SQL, tableau"
        ));

        list.add(new Resume(
                "Deepika Rao",
                "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"
        ));

        list.add(new Resume(
                "Aditya Kumar",
                "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"
        ));

        list.add(new Resume(
                "Meera Iyer",
                "python, R, statistics, ML, regression, clustering, Power-BI"
        ));

        return list;
    }

    private static List<JobDescription> prepareJobDataset() {

        List<JobDescription> jobs = new ArrayList<>();

        jobs.add(new JobDescription(
                "Kakao",
                "ML Engineer",
                "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"
        ));

        jobs.add(new JobDescription(
                "Naver",
                "Backend Engineer",
                "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"
        ));

        jobs.add(new JobDescription(
                "Line",
                "Frontend Engineer",
                "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"
        ));

        return jobs;
    }
}