package semantic

import (
	"context"
	"fmt"
	"net"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	grpcretry "github.com/grpc-ecosystem/go-grpc-middleware/retry"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/milvusclient"
	"goodkind.io/lm-semantic-search/embedding"
	"goodkind.io/lm-semantic-search/internal/config"
	"goodkind.io/lm-semantic-search/internal/model"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

const reuseLookupTestDimension = 4096

type recordedReuseRequest struct {
	Collection   string
	Filter       string
	OutputFields []string
	IDs          []string
}

type reuseLookupRow struct {
	id             string
	content        string
	contentHash    *string
	embeddingModel *string
	vector         []float32
}

type reuseLookupServer struct {
	milvuspb.UnimplementedMilvusServiceServer

	mutex            sync.Mutex
	rows             []reuseLookupRow
	requests         []recordedReuseRequest
	consistencies    []commonpb.ConsistencyLevel
	queryErr         error
	getErr           error
	getResponse      func([]string, []reuseLookupRow) *milvuspb.QueryResults
	describeResponse func(*milvuspb.DescribeCollectionRequest) (
		*milvuspb.DescribeCollectionResponse,
		error,
	)
	describeCalls        atomic.Int32
	catalogPresent       bool
	catalogDescribeCalls atomic.Int32
	mutationCalls        atomic.Int32
	schemaMutationCalls  atomic.Int32
}

type reuseLookupCountingEmbedder struct {
	calls atomic.Int32
}

func (embedder *reuseLookupCountingEmbedder) Embed(
	context.Context,
	string,
) ([]float32, error) {
	embedder.calls.Add(1)
	return make([]float32, reuseLookupTestDimension), nil
}

func (embedder *reuseLookupCountingEmbedder) EmbedBatch(
	context.Context,
	[]string,
) (embedding.BatchResult, error) {
	embedder.calls.Add(1)
	return embedding.BatchResult{}, nil
}

func (*reuseLookupCountingEmbedder) ProviderName() model.EmbeddingProvider {
	return "reuse-lookup-counting"
}

func (*reuseLookupCountingEmbedder) Health(context.Context) error {
	return nil
}

func (embedder *reuseLookupCountingEmbedder) callCount() int32 {
	return embedder.calls.Load()
}

func (server *reuseLookupServer) Connect(
	context.Context,
	*milvuspb.ConnectRequest,
) (*milvuspb.ConnectResponse, error) {
	return &milvuspb.ConnectResponse{
		Status:     reuseLookupSuccessStatus(),
		Identifier: 1,
	}, nil
}

func (server *reuseLookupServer) DescribeCollection(
	_ context.Context,
	request *milvuspb.DescribeCollectionRequest,
) (*milvuspb.DescribeCollectionResponse, error) {
	primaryKey := idFieldName
	if strings.HasPrefix(request.GetCollectionName(), reuseCatalogCollectionPrefix) {
		server.catalogDescribeCalls.Add(1)
		primaryKey = reuseCatalogRowKeyFieldName
	}

	if primaryKey == reuseCatalogRowKeyFieldName && !server.catalogPresent {
		return &milvuspb.DescribeCollectionResponse{
			Status: &commonpb.Status{
				ErrorCode: commonpb.ErrorCode_CollectionNotExists,
				Reason:    "collection not found",
			},
		}, nil
	}

	server.describeCalls.Add(1)
	if server.describeResponse != nil {
		return server.describeResponse(request)
	}

	return &milvuspb.DescribeCollectionResponse{
		Status:         reuseLookupSuccessStatus(),
		CollectionName: request.GetCollectionName(),
		Schema: &schemapb.CollectionSchema{
			Fields: []*schemapb.FieldSchema{
				{Name: primaryKey, DataType: schemapb.DataType_VarChar, IsPrimaryKey: true},
				{Name: contentFieldName, DataType: schemapb.DataType_VarChar},
				{Name: relativePathFieldName, DataType: schemapb.DataType_VarChar},
				{Name: splitPartFieldName, DataType: schemapb.DataType_Int64, Nullable: true},
				{Name: contentHashFieldName, DataType: schemapb.DataType_VarChar, Nullable: true},
				{
					Name:     embeddingModelFieldName,
					DataType: schemapb.DataType_VarChar,
					Nullable: true,
				},
				{
					Name:     denseVectorFieldName,
					DataType: schemapb.DataType_FloatVector,
					TypeParams: []*commonpb.KeyValuePair{
						{
							Key:   "dim",
							Value: strconv.Itoa(reuseLookupTestDimension),
						},
					},
				},
			},
		},
	}, nil
}

func (server *reuseLookupServer) HasCollection(
	_ context.Context,
	request *milvuspb.HasCollectionRequest,
) (*milvuspb.BoolResponse, error) {
	return &milvuspb.BoolResponse{
		Status: reuseLookupSuccessStatus(),
		Value: server.catalogPresent ||
			!strings.HasPrefix(request.GetCollectionName(), reuseCatalogCollectionPrefix),
	}, nil
}

func (server *reuseLookupServer) Insert(
	context.Context,
	*milvuspb.InsertRequest,
) (*milvuspb.MutationResult, error) {
	server.mutationCalls.Add(1)
	return &milvuspb.MutationResult{Status: reuseLookupSuccessStatus()}, nil
}

func (server *reuseLookupServer) Delete(
	context.Context,
	*milvuspb.DeleteRequest,
) (*milvuspb.MutationResult, error) {
	server.mutationCalls.Add(1)
	return &milvuspb.MutationResult{Status: reuseLookupSuccessStatus()}, nil
}

func (server *reuseLookupServer) Upsert(
	context.Context,
	*milvuspb.UpsertRequest,
) (*milvuspb.MutationResult, error) {
	server.mutationCalls.Add(1)
	return &milvuspb.MutationResult{Status: reuseLookupSuccessStatus()}, nil
}

func (server *reuseLookupServer) mutationCallCount() int32 {
	return server.mutationCalls.Load()
}

func (server *reuseLookupServer) describeCallCount() int32 {
	return server.describeCalls.Load()
}

func (server *reuseLookupServer) catalogDescribeCallCount() int32 {
	return server.catalogDescribeCalls.Load()
}

func (server *reuseLookupServer) schemaMutationCallCount() int32 {
	return server.schemaMutationCalls.Load()
}

func (server *reuseLookupServer) CreateCollection(
	context.Context,
	*milvuspb.CreateCollectionRequest,
) (*commonpb.Status, error) {
	server.schemaMutationCalls.Add(1)
	return reuseLookupSuccessStatus(), nil
}

func (server *reuseLookupServer) DropCollection(
	context.Context,
	*milvuspb.DropCollectionRequest,
) (*commonpb.Status, error) {
	server.schemaMutationCalls.Add(1)
	return reuseLookupSuccessStatus(), nil
}

func (server *reuseLookupServer) AddCollectionField(
	context.Context,
	*milvuspb.AddCollectionFieldRequest,
) (*commonpb.Status, error) {
	server.schemaMutationCalls.Add(1)
	return reuseLookupSuccessStatus(), nil
}

func (server *reuseLookupServer) CreateIndex(
	context.Context,
	*milvuspb.CreateIndexRequest,
) (*commonpb.Status, error) {
	server.schemaMutationCalls.Add(1)
	return reuseLookupSuccessStatus(), nil
}

func (server *reuseLookupServer) Query(
	_ context.Context,
	request *milvuspb.QueryRequest,
) (*milvuspb.QueryResults, error) {
	ids := reuseLookupRequestIDs(request.GetExpr())

	if strings.HasPrefix(request.GetCollectionName(), reuseCatalogCollectionPrefix) {
		ids = reuseLookupFilterValues(request.GetExpr(), reuseCatalogRowKeyFieldName)
	}

	server.mutex.Lock()
	server.requests = append(
		server.requests,
		recordedReuseRequest{
			Collection:   request.GetCollectionName(),
			Filter:       request.GetExpr(),
			OutputFields: slices.Clone(request.GetOutputFields()),
			IDs:          ids,
		},
	)
	server.consistencies = append(server.consistencies, request.GetConsistencyLevel())
	rows := server.matchingRows(request.GetExpr(), ids)
	queryErr := server.queryErr
	getErr := server.getErr
	getResponse := server.getResponse
	server.mutex.Unlock()

	if slices.Contains(request.GetOutputFields(), denseVectorFieldName) && len(ids) == 0 {
		return nil, status.Error(
			codes.InvalidArgument,
			"scalar candidate discovery requested vector",
		)
	}

	if len(ids) == 0 && queryErr != nil {
		return nil, queryErr
	}

	if len(ids) > 0 && getErr != nil {
		return nil, getErr
	}

	if len(ids) > 0 && getResponse != nil {
		return getResponse(request.GetOutputFields(), rows), nil
	}

	return reuseLookupQueryResults(request.GetOutputFields(), rows), nil
}

func (server *reuseLookupServer) matchingRows(filter string, ids []string) []reuseLookupRow {
	rows := make([]reuseLookupRow, 0, len(server.rows))
	for _, row := range server.rows {
		if slices.Contains(ids, row.id) {
			rows = append(rows, row)
		}
	}

	if len(ids) == 0 && strings.Contains(filter, contentHashFieldName+" is null") {
		contents := reuseLookupFilterValues(filter, contentFieldName)

		rows = rows[:0]
		for _, row := range server.rows {
			if row.contentHash == nil && slices.Contains(contents, row.content) {
				rows = append(rows, row)
			}
		}
	}

	if len(ids) == 0 && !strings.Contains(filter, contentHashFieldName+" is null") {
		hashes := reuseLookupFilterValues(filter, contentHashFieldName)

		rows = rows[:0]
		for _, row := range server.rows {
			if row.contentHash != nil && slices.Contains(hashes, *row.contentHash) {
				rows = append(rows, row)
			}
		}
	}

	minimumID, hasMinimumID := reuseLookupFilterGreaterThan(filter, idFieldName)
	if !hasMinimumID {
		return rows
	}

	filteredRows := rows[:0]
	for _, row := range rows {
		if row.id > minimumID {
			filteredRows = append(filteredRows, row)
		}
	}

	return filteredRows
}

func (server *reuseLookupServer) snapshot() ([]recordedReuseRequest, []commonpb.ConsistencyLevel) {
	server.mutex.Lock()
	defer server.mutex.Unlock()

	return slices.Clone(server.requests), slices.Clone(server.consistencies)
}

func reuseLookupRequestIDs(filter string) []string {
	return reuseLookupFilterValues(filter, idFieldName)
}

func reuseLookupFilterValues(filter string, fieldName string) []string {
	prefix := fieldName + " in ["
	start := strings.Index(filter, prefix)
	isList := true
	if start < 0 {
		prefix = fieldName + " == "
		start = strings.Index(filter, prefix)
		isList = false
	}

	if start < 0 {
		return nil
	}

	start += len(prefix)
	var ids []string

	for index := start; index < len(filter); {
		for index < len(filter) && filter[index] == ' ' {
			index++
		}

		if index >= len(filter) || filter[index] == ']' {
			return ids
		}

		if filter[index] != '"' {
			return nil
		}

		valueStart := index

		index++
		for index < len(filter) {
			if filter[index] == '\\' {
				index += 2
				continue
			}

			if filter[index] == '"' {
				break
			}

			index++
		}

		if index >= len(filter) {
			return nil
		}

		value, err := strconv.Unquote(filter[valueStart : index+1])
		if err != nil {
			return nil
		}

		ids = append(ids, value)
		if !isList {
			return ids
		}

		index++
		for index < len(filter) && filter[index] == ' ' {
			index++
		}

		if index < len(filter) && filter[index] == ',' {
			index++
		}
	}

	return ids
}

func reuseLookupFilterGreaterThan(filter string, fieldName string) (string, bool) {
	prefix := fieldName + " > "
	start := strings.LastIndex(filter, prefix)
	if start < 0 {
		return "", false
	}

	start += len(prefix)
	if start >= len(filter) || filter[start] != '"' {
		return "", false
	}

	end := start + 1
	for end < len(filter) {
		if filter[end] == '\\' {
			end += 2
			continue
		}

		if filter[end] == '"' {
			break
		}

		end++
	}

	if end >= len(filter) {
		return "", false
	}

	value, err := strconv.Unquote(filter[start : end+1])
	if err != nil {
		return "", false
	}

	return value, true
}

func reuseLookupQueryResults(outputFields []string, rows []reuseLookupRow) *milvuspb.QueryResults {
	fields := make([]*schemapb.FieldData, 0, len(outputFields))
	for _, outputField := range outputFields {
		switch outputField {
		case idFieldName, reuseCatalogRowKeyFieldName:
			ids := make([]string, 0, len(rows))
			for _, row := range rows {
				ids = append(ids, row.id)
			}

			fields = append(fields, column.NewColumnVarChar(outputField, ids).FieldData())
		case contentFieldName:
			contents := make([]string, 0, len(rows))
			for _, row := range rows {
				contents = append(contents, row.content)
			}

			fields = append(fields, column.NewColumnVarChar(contentFieldName, contents).FieldData())
		case contentHashFieldName:
			hashes := make([]string, 0, len(rows))

			valid := make([]bool, 0, len(rows))
			for _, row := range rows {
				if row.contentHash == nil {
					hashes = append(hashes, "")
					valid = append(valid, false)
					continue
				}

				hashes = append(hashes, *row.contentHash)
				valid = append(valid, true)
			}

			field := column.NewColumnVarChar(contentHashFieldName, hashes).FieldData()
			field.ValidData = valid
			fields = append(fields, field)
		case embeddingModelFieldName:
			models := make([]string, 0, len(rows))

			valid := make([]bool, 0, len(rows))
			for _, row := range rows {
				if row.embeddingModel == nil {
					models = append(models, "")
					valid = append(valid, false)
					continue
				}

				models = append(models, *row.embeddingModel)
				valid = append(valid, true)
			}

			field := column.NewColumnVarChar(embeddingModelFieldName, models).FieldData()
			field.ValidData = valid
			fields = append(fields, field)
		case denseVectorFieldName:
			vectors := make([][]float32, 0, len(rows))
			for _, row := range rows {
				if row.vector == nil {
					vectors = append(vectors, make([]float32, reuseLookupTestDimension))
					continue
				}

				vectors = append(vectors, row.vector)
			}

			dimension := reuseLookupTestDimension
			if len(vectors) > 0 {
				dimension = len(vectors[0])
			}

			fields = append(
				fields,
				column.NewColumnFloatVector(denseVectorFieldName, dimension, vectors).FieldData(),
			)
		}
	}

	return &milvuspb.QueryResults{
		Status:       reuseLookupSuccessStatus(),
		FieldsData:   fields,
		OutputFields: outputFields,
	}
}

func reuseLookupSuccessStatus() *commonpb.Status {
	return &commonpb.Status{ErrorCode: commonpb.ErrorCode_Success}
}

func reuseLookupDescribeResponse(
	request *milvuspb.DescribeCollectionRequest,
	fields ...*schemapb.FieldSchema,
) *milvuspb.DescribeCollectionResponse {
	return &milvuspb.DescribeCollectionResponse{
		Status:         reuseLookupSuccessStatus(),
		CollectionName: request.GetCollectionName(),
		Schema:         &schemapb.CollectionSchema{Fields: fields},
	}
}

func newReuseLookupTestService(t *testing.T, rows []reuseLookupRow) (*Service, *reuseLookupServer) {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen for fake Milvus: %v", err)
	}

	server := &reuseLookupServer{rows: rows}
	grpcServer := grpc.NewServer()
	milvuspb.RegisterMilvusServiceServer(grpcServer, server)
	go func() {
		_ = grpcServer.Serve(listener)
	}()
	t.Cleanup(grpcServer.Stop)

	client, err := milvusclient.New(
		context.Background(),
		&milvusclient.ClientConfig{
			TelemetryConfig: &milvusclient.TelemetryConfig{Enabled: false},
			Address:         listener.Addr().String(),
			DialOptions: []grpc.DialOption{
				grpc.WithDefaultCallOptions(grpcretry.WithMax(0)),
			},
		},
	)
	if err != nil {
		t.Fatalf("construct Milvus client: %v", err)
	}

	t.Cleanup(func() {
		if closeErr := client.Close(context.Background()); closeErr != nil {
			t.Errorf("close Milvus client: %v", closeErr)
		}
	})

	return &Service{
		cfg: config.Config{
			EmbeddingDimension: reuseLookupTestDimension,
			EmbeddingModel:     "current-model",
		},
		milvus: client,
	}, server
}

func newPublicReuseLookupTestService(
	t *testing.T,
	rows []reuseLookupRow,
) (*Service, *reuseLookupServer, *reuseLookupCountingEmbedder) {
	t.Helper()
	service, server := newReuseLookupTestService(t, rows)
	embedder := &reuseLookupCountingEmbedder{}
	service.embedder = embedder
	service.available.Store(true)
	reuseIdentity := &reuseIdentityMigration{}
	reuseIdentity.once.Do(func() {})
	service.ensuredReuseIdentityColumns.Store("reuse_source", reuseIdentity)
	service.residency = newCollectionResidencyController(residencyControllerConfig{
		waitTimeout: time.Second,
		idleTimeout: time.Minute,
		loadCeiling: time.Second,
		load: func(context.Context, string) error {
			return nil
		},
		unload: func(context.Context, string) error {
			return nil
		},
	})
	t.Cleanup(func() {
		if err := service.residency.Close(context.Background()); err != nil {
			t.Errorf("close reuse lookup residency controller: %v", err)
		}
	})

	return service, server, embedder
}

func loadReuseLookupRows(t *testing.T, service *Service, contents []string) map[string][]float32 {
	t.Helper()

	contentsByHash := make(map[string]string, len(contents))
	for _, content := range contents {
		contentsByHash[contentHash(content)] = content
	}

	reuse := make(map[string]model.ReuseVector)
	if err := service.loadCollectionReuseFromSource(
		context.Background(),
		"reuse_source",
		contentsByHash,
		reuse,
	); err != nil {
		t.Fatalf("load collection reuse: %v", err)
	}

	return reuseVectorsOnly(reuse)
}

func reuseVectorsOnly(reuse map[string]model.ReuseVector) map[string][]float32 {
	vectors := make(map[string][]float32, len(reuse))
	for key, reused := range reuse {
		vectors[key] = reused.Vector
	}

	return vectors
}

func loadReuseLookupRowsResult(
	service *Service,
	contents []string,
) (map[string][]float32, error) {
	contentsByHash := make(map[string]string, len(contents))
	for _, content := range contents {
		contentsByHash[contentHash(content)] = content
	}

	reuse := make(map[string]model.ReuseVector)
	err := service.loadCollectionReuseFromSource(
		context.Background(),
		"reuse_source",
		contentsByHash,
		reuse,
	)

	return reuseVectorsOnly(reuse), err
}

func TestReuseVectorFetchBatchFitsExactBudget(t *testing.T) {
	ids := []string{"first", "second"}
	batches, err := packReuseVectorCandidateIDs(
		ids,
		reuseVectorFetchBudgetBytes/2,
		reuseVectorFetchBudgetBytes,
	)
	if err != nil {
		t.Fatalf("pack exact-budget candidates: %v", err)
	}

	if len(batches) != 1 || !slices.Equal(batches[0], ids) {
		t.Fatalf("batches = %v, want one exact-budget batch", batches)
	}
}

func TestReuseVectorFetchBatchSplitsOneByteOverBudget(t *testing.T) {
	ids := []string{"first", "second"}
	batches, err := packReuseVectorCandidateIDs(
		ids,
		reuseVectorFetchBudgetBytes/2+1,
		reuseVectorFetchBudgetBytes,
	)
	if err != nil {
		t.Fatalf("pack over-budget candidates: %v", err)
	}

	if len(batches) != 2 || !slices.Equal(batches[0], ids[:1]) ||
		!slices.Equal(batches[1], ids[1:]) {
		t.Fatalf("batches = %v, want two nonempty batches", batches)
	}
}

func TestReuseVectorFetchBatchNeverReturnsEmptyBatch(t *testing.T) {
	candidates := reuseVectorCandidateByID{
		"third":  {id: "third"},
		"first":  {id: "first"},
		"second": {id: "second"},
	}
	batches, err := packReuseVectorCandidates(candidates, reuseLookupTestDimension)
	if err != nil {
		t.Fatalf("pack candidates: %v", err)
	}

	for batchIndex, batch := range batches {
		if len(batch) == 0 {
			t.Fatalf("batch %d is empty", batchIndex)
		}
	}

	flattened := make([]string, 0, len(candidates))
	rowBytes, err := estimatedReuseVectorRowBytes(reuseLookupTestDimension)
	if err != nil {
		t.Fatalf("estimate candidate bytes: %v", err)
	}

	for _, batch := range batches {
		if int64(len(batch))*rowBytes > reuseVectorFetchBudgetBytes {
			t.Fatalf("batch estimated bytes exceed budget: %d", int64(len(batch))*rowBytes)
		}

		flattened = append(flattened, batch...)
	}

	if !slices.Equal(flattened, []string{"first", "second", "third"}) {
		t.Fatalf("packed IDs = %v, want deterministic order", flattened)
	}
}

func TestReuseVectorFetchBatchesSelectedIDs(t *testing.T) {
	firstContent := "first selected content"
	secondContent := "second selected content"
	service, server := newReuseLookupTestService(
		t,
		[]reuseLookupRow{
			{
				id:             "second",
				content:        secondContent,
				contentHash:    ptr(contentHash(secondContent)),
				embeddingModel: ptr("current-model"),
			},
			{
				id:             "first",
				content:        firstContent,
				contentHash:    ptr(contentHash(firstContent)),
				embeddingModel: ptr("current-model"),
			},
		},
	)

	reuse := loadReuseLookupRows(t, service, []string{secondContent, firstContent})
	if len(reuse) != 2 {
		t.Fatalf("reuse vector count = %d, want 2", len(reuse))
	}

	requests, _ := server.snapshot()
	getRequests := make([]recordedReuseRequest, 0)

	for _, request := range requests {
		if len(request.IDs) > 0 && slices.Contains(request.OutputFields, denseVectorFieldName) {
			getRequests = append(getRequests, request)
		}
	}

	if len(getRequests) != 1 {
		t.Fatalf("selected vector Get requests = %d, want 1", len(getRequests))
	}

	if !slices.Equal(getRequests[0].IDs, []string{"first", "second"}) {
		t.Fatalf("selected vector Get IDs = %v, want deterministic batch", getRequests[0].IDs)
	}
}

func TestReuseVectorFetchBatchRejectsOversizedRow(t *testing.T) {
	candidates := reuseVectorCandidateByID{"oversized": {id: "oversized"}}
	dimension := int(reuseVectorFetchBudgetBytes / 4)
	if _, err := packReuseVectorCandidates(candidates, dimension); err == nil {
		t.Fatal("pack oversized row succeeded, want error")
	}

	if _, err := packReuseVectorCandidates(candidates, 0); err == nil {
		t.Fatal("pack zero dimension succeeded, want error")
	}
}

func TestReuseSelectedRowValidation(t *testing.T) {
	content := "selected content"
	requestedRow := reuseLookupRow{
		id:             "selected",
		content:        content,
		contentHash:    ptr(contentHash(content)),
		embeddingModel: ptr("current-model"),
	}

	tests := []struct {
		name      string
		configure func(*reuseLookupServer)
	}{
		{
			name: "missing column",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, rows []reuseLookupRow) *milvuspb.QueryResults {
					result := reuseLookupQueryResults(outputFields, rows)
					result.FieldsData = result.FieldsData[:len(result.FieldsData)-1]

					return result
				}
			},
		},
		{
			name: "unknown ID",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, _ []reuseLookupRow) *milvuspb.QueryResults {
					row := requestedRow
					row.id = "unknown"

					return reuseLookupQueryResults(outputFields, []reuseLookupRow{row})
				}
			},
		},
		{
			name: "duplicate ID",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, _ []reuseLookupRow) *milvuspb.QueryResults {
					return reuseLookupQueryResults(
						outputFields,
						[]reuseLookupRow{requestedRow, requestedRow},
					)
				}
			},
		},
		{
			name: "hash collision",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, _ []reuseLookupRow) *milvuspb.QueryResults {
					row := requestedRow
					row.content = "different content"

					return reuseLookupQueryResults(outputFields, []reuseLookupRow{row})
				}
			},
		},
		{
			name: "nullable model decode failure",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, rows []reuseLookupRow) *milvuspb.QueryResults {
					result := reuseLookupQueryResults(outputFields, rows)
					for fieldIndex, field := range result.FieldsData {
						if field.GetFieldName() == embeddingModelFieldName {
							result.FieldsData[fieldIndex] = column.NewColumnInt64(
								embeddingModelFieldName,
								[]int64{1},
							).FieldData()
						}
					}

					return result
				}
			},
		},
		{
			name: "vector decode failure",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, rows []reuseLookupRow) *milvuspb.QueryResults {
					result := reuseLookupQueryResults(outputFields, rows)
					for fieldIndex, field := range result.FieldsData {
						if field.GetFieldName() == denseVectorFieldName {
							result.FieldsData[fieldIndex] = column.NewColumnVarChar(
								denseVectorFieldName,
								[]string{"not a vector"},
							).FieldData()
						}
					}

					return result
				}
			},
		},
		{
			name: "dimension mismatch",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, _ []reuseLookupRow) *milvuspb.QueryResults {
					row := requestedRow
					row.vector = make([]float32, reuseLookupTestDimension-1)

					return reuseLookupQueryResults(outputFields, []reuseLookupRow{row})
				}
			},
		},
		{
			name: "incompatible model identity",
			configure: func(server *reuseLookupServer) {
				server.getResponse = func(outputFields []string, _ []reuseLookupRow) *milvuspb.QueryResults {
					row := requestedRow
					row.embeddingModel = ptr("different-model")

					return reuseLookupQueryResults(outputFields, []reuseLookupRow{row})
				}
			},
		},
		{
			name: "Query failure",
			configure: func(server *reuseLookupServer) {
				server.queryErr = status.Error(codes.Unavailable, "query failed")
			},
		},
		{
			name: "Get failure",
			configure: func(server *reuseLookupServer) {
				server.getErr = status.Error(codes.Unavailable, "get failed")
			},
		},
	}
	for _, testCase := range tests {
		t.Run(
			testCase.name,
			func(t *testing.T) {
				service, server := newReuseLookupTestService(t, []reuseLookupRow{requestedRow})
				testCase.configure(server)
				reuse, err := loadReuseLookupRowsResult(service, []string{content})
				if err == nil {
					t.Fatal("reuse lookup succeeded, want error")
				}

				if len(reuse) != 0 {
					t.Fatalf("reuse vectors = %d, want none after validation failure", len(reuse))
				}
			},
		)
	}
}

func TestReuseReadErrorHasNoSideEffects(t *testing.T) {
	content := "error boundary content"
	row := reuseLookupRow{
		id:             "selected",
		content:        content,
		contentHash:    ptr(contentHash(content)),
		embeddingModel: ptr("current-model"),
	}

	tests := []struct {
		name      string
		configure func(*reuseLookupServer)
		wantText  string
	}{
		{
			name: "scalar Query",
			configure: func(server *reuseLookupServer) {
				server.queryErr = status.Error(codes.Unavailable, "authoritative query failure")
			},
			wantText: "authoritative query failure",
		},
		{
			name: "selected Get",
			configure: func(server *reuseLookupServer) {
				server.getErr = status.Error(codes.Unavailable, "authoritative get failure")
			},
			wantText: "authoritative get failure",
		},
	}
	for _, testCase := range tests {
		t.Run(
			testCase.name,
			func(t *testing.T) {
				service, server, embedder := newPublicReuseLookupTestService(
					t,
					[]reuseLookupRow{row},
				)
				testCase.configure(server)

				reuse, err := service.LoadReuseVectorsForContents(
					context.Background(),
					"reuse_source",
					[]model.StoredChunk{{Content: content}},
				)
				if status.Code(err) != codes.Unavailable ||
					!strings.Contains(err.Error(), testCase.wantText) {
					t.Fatalf(
						"LoadReuseVectorsForContents error = %v, want unavailable %q",
						err,
						testCase.wantText,
					)
				}

				if reuse != nil {
					t.Fatalf("reuse = %v, want nil on authoritative read error", reuse)
				}

				if embedder.callCount() != 0 {
					t.Fatalf("embedding calls = %d, want 0", embedder.callCount())
				}

				if server.mutationCallCount() != 0 {
					t.Fatalf("Milvus mutation calls = %d, want 0", server.mutationCallCount())
				}
			},
		)
	}
}

func TestBoundedContentReuseReadsCatalogAndTarget(t *testing.T) {
	const (
		catalogContent = "catalog content"
		targetContent  = "target content"
		target         = "reuse_source"
		modelName      = "current-model"
	)

	catalogVector := make([]float32, reuseLookupTestDimension)
	catalogVector[0] = 1
	targetVector := make([]float32, reuseLookupTestDimension)
	targetVector[0] = 2
	service, server, _ := newPublicReuseLookupTestService(
		t,
		[]reuseLookupRow{
			{id: reuseCatalogRowKey(contentHash(catalogContent), modelName), vector: catalogVector},
			{
				id:             "target-row",
				content:        targetContent,
				contentHash:    ptr(contentHash(targetContent)),
				embeddingModel: ptr(modelName),
				vector:         targetVector,
			},
		},
	)
	server.catalogPresent = true
	service.cfg.RegistryPath = filepath.Join(t.TempDir(), "missing-registry.json")

	reuse, err := service.LoadReuseVectorsForContentsInCollection(
		context.Background(),
		target,
		[]model.StoredChunk{
			{Content: catalogContent},
			{Content: targetContent},
			{Content: "unmatched"},
		},
	)
	if err != nil {
		t.Fatalf("load reuse from the catalog and target: %v", err)
	}

	if len(reuse) != 2 ||
		!slices.Equal(reuse[contentVectorKey(catalogContent)].Vector, catalogVector) ||
		!slices.Equal(reuse[contentVectorKey(targetContent)].Vector, targetVector) {
		t.Fatalf("want vectors from the catalog and target, got %d matches", len(reuse))
	}

	if got := reuse[contentVectorKey(catalogContent)].Origin; got != model.ReuseOriginCatalog {
		t.Fatalf("catalog vector source = %v, want shared catalog", got)
	}

	if got := reuse[contentVectorKey(targetContent)].Origin; got != model.ReuseOriginOther {
		t.Fatalf("target vector source = %v, want other", got)
	}

	catalog := reuseCatalogCollectionName(service.cfg, reuseLookupTestDimension)

	requests, _ := server.snapshot()
	for _, request := range requests {
		if request.Collection != catalog && request.Collection != target {
			t.Fatalf("read unexpected collection %q", request.Collection)
		}
	}
}

func TestCatalogReuseDiscoversUnsetModelDimensionOnce(t *testing.T) {
	const content = "catalog dimension sample"
	const modelName = "current-model"
	vector := make([]float32, reuseLookupTestDimension)
	vector[0] = 1
	service, server, embedder := newPublicReuseLookupTestService(
		t,
		[]reuseLookupRow{
			{
				id:     reuseCatalogRowKey(contentHash(content), modelName),
				vector: vector,
			},
		},
	)
	service.cfg.EmbeddingDimension = 0
	server.catalogPresent = true

	for range 2 {
		reuse, err := service.LoadReuseVectorsForContentsInCollection(
			context.Background(),
			"reuse_source",
			[]model.StoredChunk{{Content: content}},
		)
		if err != nil {
			t.Fatalf("load catalog reuse: %v", err)
		}

		match := reuse[contentVectorKey(content)]
		if match.Origin != model.ReuseOriginCatalog || !slices.Equal(match.Vector, vector) {
			t.Fatal("catalog did not supply the existing vector")
		}
	}

	if got := embedder.callCount(); got != 1 {
		t.Fatalf("dimension probe called the provider %d times, want 1", got)
	}
}

func TestLoadReuseVectorsForContentsUsesSourceSchemaDimension(t *testing.T) {
	content := "schema dimension reuse content"
	vector := make([]float32, reuseLookupTestDimension)
	vector[0] = 1.25
	vector[len(vector)-1] = -2.5
	service, server, embedder := newPublicReuseLookupTestService(
		t,
		[]reuseLookupRow{
			{
				id:             "selected",
				content:        content,
				contentHash:    ptr(contentHash(content)),
				embeddingModel: ptr("current-model"),
				vector:         vector,
			},
		},
	)
	service.cfg.EmbeddingDimension = 0
	service.observeCatalogDimension([][]float32{vector})

	reuse, err := service.LoadReuseVectorsForContents(
		context.Background(),
		"reuse_source",
		[]model.StoredChunk{{Content: content}},
	)
	if err != nil {
		t.Fatalf("LoadReuseVectorsForContents: %v", err)
	}

	if !slices.Equal(reuse[contentVectorKey(content)].Vector, vector) {
		t.Fatal("reused vector does not match selected source vector")
	}

	requests, _ := server.snapshot()
	if ids := reuseLookupGetIDs(requests); !slices.Equal(ids, []string{"selected"}) {
		t.Fatalf("selected vector Get IDs = %v, want selected", ids)
	}

	requestCounts := map[string]int{"scalar": 0, "selected": 0}

	for _, request := range requests {
		if len(request.IDs) == 0 {
			requestCounts["scalar"]++
			continue
		}

		requestCounts["selected"]++
	}

	if requestCounts["scalar"] == 0 || requestCounts["selected"] != 1 {
		t.Fatalf("reuse requests = %v, want scalar discovery and one selected Get", requestCounts)
	}

	if embedder.callCount() != 0 {
		t.Fatalf("embedding calls = %d, want 0", embedder.callCount())
	}

	if server.mutationCallCount() != 0 {
		t.Fatalf("Milvus mutation calls = %d, want 0", server.mutationCallCount())
	}

	if server.schemaMutationCallCount() != 0 {
		t.Fatalf("Milvus schema mutation calls = %d, want 0", server.schemaMutationCallCount())
	}

	if server.catalogDescribeCallCount() != 1 {
		t.Fatalf(
			"reuse catalog DescribeCollection calls = %d, want 1",
			server.catalogDescribeCallCount(),
		)
	}
}

func TestReuseSourceDimensionErrorsAreAuthoritative(t *testing.T) {
	content := "schema validation content"
	row := reuseLookupRow{
		id:             "selected",
		content:        content,
		contentHash:    ptr(contentHash(content)),
		embeddingModel: ptr("current-model"),
		vector:         make([]float32, reuseLookupTestDimension),
	}

	tests := []struct {
		name                string
		configuredDimension int32
		describe            func(*milvuspb.DescribeCollectionRequest) (
			*milvuspb.DescribeCollectionResponse,
			error,
		)
		wantText string
	}{
		{
			name: "DescribeCollection error",
			describe: func(*milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return nil, status.Error(codes.Unavailable, "describe unavailable")
			},
			wantText: "describe unavailable",
		},
		{
			name: "missing dense field",
			describe: func(request *milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return reuseLookupDescribeResponse(request), nil
			},
			wantText: "missing vector field",
		},
		{
			name: "wrong field type",
			describe: func(request *milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return reuseLookupDescribeResponse(
					request,
					&schemapb.FieldSchema{
						Name:     denseVectorFieldName,
						DataType: schemapb.DataType_VarChar,
					},
				), nil
			},
			wantText: "must be a float vector",
		},
		{
			name: "missing dimension",
			describe: func(request *milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return reuseLookupDescribeResponse(
					request,
					&schemapb.FieldSchema{
						Name:     denseVectorFieldName,
						DataType: schemapb.DataType_FloatVector,
					},
				), nil
			},
			wantText: "no dim",
		},
		{
			name: "malformed dimension",
			describe: func(request *milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return reuseLookupDescribeResponse(
					request,
					&schemapb.FieldSchema{
						Name:       denseVectorFieldName,
						DataType:   schemapb.DataType_FloatVector,
						TypeParams: []*commonpb.KeyValuePair{{Key: "dim", Value: "invalid"}},
					},
				), nil
			},
			wantText: "bad format dim",
		},
		{
			name: "zero dimension",
			describe: func(request *milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return reuseLookupDescribeResponse(
					request,
					&schemapb.FieldSchema{
						Name:       denseVectorFieldName,
						DataType:   schemapb.DataType_FloatVector,
						TypeParams: []*commonpb.KeyValuePair{{Key: "dim", Value: "0"}},
					},
				), nil
			},
			wantText: "must be positive: 0",
		},
		{
			name: "negative dimension",
			describe: func(request *milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return reuseLookupDescribeResponse(
					request,
					&schemapb.FieldSchema{
						Name:       denseVectorFieldName,
						DataType:   schemapb.DataType_FloatVector,
						TypeParams: []*commonpb.KeyValuePair{{Key: "dim", Value: "-1"}},
					},
				), nil
			},
			wantText: "must be positive: -1",
		},
		{
			name:                "configured dimension mismatch",
			configuredDimension: 1536,
			describe: func(request *milvuspb.DescribeCollectionRequest) (
				*milvuspb.DescribeCollectionResponse,
				error,
			) {
				return reuseLookupDescribeResponse(
					request,
					&schemapb.FieldSchema{
						Name:     denseVectorFieldName,
						DataType: schemapb.DataType_FloatVector,
						TypeParams: []*commonpb.KeyValuePair{
							{Key: "dim", Value: strconv.Itoa(reuseLookupTestDimension)},
						},
					},
				), nil
			},
			wantText: "does not match configured dimension 1536",
		},
	}
	for _, testCase := range tests {
		t.Run(
			testCase.name,
			func(t *testing.T) {
				service, server, embedder := newPublicReuseLookupTestService(
					t,
					[]reuseLookupRow{row},
				)
				service.cfg.EmbeddingDimension = testCase.configuredDimension
				server.describeResponse = testCase.describe
				candidates := reuseVectorCandidateByID{
					row.id: {id: row.id, expectedContent: row.content},
				}

				reuse := make(map[string]model.ReuseVector)
				err := service.loadReuseVectorCandidates(
					context.Background(),
					"reuse_source",
					candidates,
					reuse,
				)
				if err == nil || !strings.Contains(err.Error(), testCase.wantText) {
					t.Fatalf(
						"loadReuseVectorCandidates error = %v, want %q",
						err,
						testCase.wantText,
					)
				}

				if len(reuse) != 0 {
					t.Fatalf("reuse vectors = %d, want 0", len(reuse))
				}

				if ids := reuseLookupGetIDsFromServer(server); len(ids) != 0 {
					t.Fatalf("selected vector Get IDs = %v, want none", ids)
				}

				if embedder.callCount() != 0 {
					t.Fatalf("embedding calls = %d, want 0", embedder.callCount())
				}

				if server.mutationCallCount() != 0 || server.schemaMutationCallCount() != 0 {
					t.Fatalf(
						"Milvus mutation calls = %d data and %d schema, want 0",
						server.mutationCallCount(),
						server.schemaMutationCallCount(),
					)
				}
			},
		)
	}
}

func TestReuseSourceDimensionCacheInvalidatesWithCollectionCaches(t *testing.T) {
	service, server := newReuseLookupTestService(t, nil)
	service.cfg.EmbeddingDimension = 0

	for range 2 {
		dimension, err := service.resolveReuseVectorDimension(context.Background(), "reuse_source")
		if err != nil {
			t.Fatalf("resolve cached dimension: %v", err)
		}

		if dimension != reuseLookupTestDimension {
			t.Fatalf("resolved dimension = %d, want %d", dimension, reuseLookupTestDimension)
		}
	}

	if server.describeCallCount() != 1 {
		t.Fatalf("DescribeCollection calls = %d, want 1", server.describeCallCount())
	}

	service.invalidateCollectionCaches("reuse_source")
	dimension, err := service.resolveReuseVectorDimension(context.Background(), "reuse_source")
	if err != nil {
		t.Fatalf("resolve dimension after cache invalidation: %v", err)
	}

	if dimension != reuseLookupTestDimension {
		t.Fatalf("resolved dimension = %d, want %d", dimension, reuseLookupTestDimension)
	}

	if server.describeCallCount() != 2 {
		t.Fatalf("DescribeCollection calls = %d, want 2", server.describeCallCount())
	}
}

func TestReuseSourceDimensionInvalidationRejectsInFlightCacheStore(t *testing.T) {
	const oldDimension = 1536
	service, server := newReuseLookupTestService(t, nil)
	service.cfg.EmbeddingDimension = 0
	var schemaDimension atomic.Int64
	schemaDimension.Store(oldDimension)
	describeStarted := make(chan struct{})
	releaseDescribe := make(chan struct{})
	var describeNumber atomic.Int32
	server.describeResponse = func(
		request *milvuspb.DescribeCollectionRequest,
	) (*milvuspb.DescribeCollectionResponse, error) {
		capturedDimension := schemaDimension.Load()
		if describeNumber.Add(1) == 1 {
			close(describeStarted)
			<-releaseDescribe
		}

		return reuseLookupDescribeResponse(
			request,
			&schemapb.FieldSchema{
				Name:     denseVectorFieldName,
				DataType: schemapb.DataType_FloatVector,
				TypeParams: []*commonpb.KeyValuePair{
					{
						Key:   "dim",
						Value: strconv.FormatInt(capturedDimension, 10),
					},
				},
			},
		), nil
	}
	type resolveResult struct {
		dimension int
		err       error
	}
	resultChannel := make(chan resolveResult, 1)
	go func() {
		dimension, err := service.resolveReuseVectorDimension(context.Background(), "reuse_source")
		resultChannel <- resolveResult{dimension: dimension, err: err}
	}()

	select {
	case <-describeStarted:
	case <-time.After(time.Second):
		close(releaseDescribe)
		t.Fatal("timed out waiting for DescribeCollection")
	}

	service.invalidateCollectionCaches("reuse_source")
	schemaDimension.Store(reuseLookupTestDimension)
	close(releaseDescribe)

	firstResult := <-resultChannel
	if firstResult.err != nil {
		t.Fatalf("resolve in-flight source dimension: %v", firstResult.err)
	}

	if firstResult.dimension != oldDimension {
		t.Fatalf("in-flight dimension = %d, want %d", firstResult.dimension, oldDimension)
	}

	currentDimension, err := service.resolveReuseVectorDimension(
		context.Background(),
		"reuse_source",
	)
	if err != nil {
		t.Fatalf("resolve replacement source dimension: %v", err)
	}

	if currentDimension != reuseLookupTestDimension {
		t.Fatalf("replacement dimension = %d, want %d", currentDimension, reuseLookupTestDimension)
	}

	if server.describeCallCount() != 2 {
		t.Fatalf("DescribeCollection calls = %d, want 2", server.describeCallCount())
	}
}

func TestReuseSourceDimensionRepeatedInvalidationRejectsConcurrentStores(t *testing.T) {
	const (
		oldDimension      = 1536
		readerCount       = 8
		invalidationCount = 5
	)
	service, server := newReuseLookupTestService(t, nil)
	service.cfg.EmbeddingDimension = 0
	var schemaDimension atomic.Int64
	schemaDimension.Store(oldDimension)
	allDescribesStarted := make(chan struct{})
	releaseDescribes := make(chan struct{})
	var startedCount atomic.Int32
	server.describeResponse = func(
		request *milvuspb.DescribeCollectionRequest,
	) (*milvuspb.DescribeCollectionResponse, error) {
		capturedDimension := schemaDimension.Load()
		if startedCount.Add(1) == readerCount {
			close(allDescribesStarted)
		}

		<-releaseDescribes

		return reuseLookupDescribeResponse(
			request,
			&schemapb.FieldSchema{
				Name:     denseVectorFieldName,
				DataType: schemapb.DataType_FloatVector,
				TypeParams: []*commonpb.KeyValuePair{
					{
						Key:   "dim",
						Value: strconv.FormatInt(capturedDimension, 10),
					},
				},
			},
		), nil
	}
	type resolveResult struct {
		dimension int
		err       error
	}

	resultChannel := make(chan resolveResult, readerCount)
	for range readerCount {
		go func() {
			dimension, err := service.resolveReuseVectorDimension(
				context.Background(),
				"reuse_source",
			)
			resultChannel <- resolveResult{dimension: dimension, err: err}
		}()
	}

	select {
	case <-allDescribesStarted:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for concurrent DescribeCollection calls")
	}

	for range invalidationCount {
		service.invalidateCollectionCaches("reuse_source")
	}

	schemaDimension.Store(reuseLookupTestDimension)
	close(releaseDescribes)

	for range readerCount {
		result := <-resultChannel
		if result.err != nil {
			t.Fatalf("resolve concurrent source dimension: %v", result.err)
		}

		if result.dimension != oldDimension {
			t.Fatalf("in-flight dimension = %d, want %d", result.dimension, oldDimension)
		}
	}

	currentDimension, err := service.resolveReuseVectorDimension(
		context.Background(),
		"reuse_source",
	)
	if err != nil {
		t.Fatalf("resolve replacement source dimension: %v", err)
	}

	if currentDimension != reuseLookupTestDimension {
		t.Fatalf("replacement dimension = %d, want %d", currentDimension, reuseLookupTestDimension)
	}

	wantDescribeCalls := int32(readerCount + 1)
	if server.describeCallCount() != wantDescribeCalls {
		t.Fatalf(
			"DescribeCollection calls = %d, want %d",
			server.describeCallCount(),
			wantDescribeCalls,
		)
	}
}

func TestReuseSourceDimensionCacheStoresOnlySuccessfulResults(t *testing.T) {
	service, server := newReuseLookupTestService(t, nil)
	service.cfg.EmbeddingDimension = 0
	server.describeResponse = func(
		request *milvuspb.DescribeCollectionRequest,
	) (*milvuspb.DescribeCollectionResponse, error) {
		return reuseLookupDescribeResponse(
			request,
			&schemapb.FieldSchema{
				Name:       denseVectorFieldName,
				DataType:   schemapb.DataType_FloatVector,
				TypeParams: []*commonpb.KeyValuePair{{Key: "dim", Value: "0"}},
			},
		), nil
	}

	if _, err := service.resolveReuseVectorDimension(
		context.Background(),
		"reuse_source",
	); err == nil {
		t.Fatal("resolve zero source dimension succeeded, want error")
	}

	server.describeResponse = nil
	dimension, err := service.resolveReuseVectorDimension(context.Background(), "reuse_source")
	if err != nil {
		t.Fatalf("resolve source dimension after correction: %v", err)
	}

	if dimension != reuseLookupTestDimension {
		t.Fatalf("resolved dimension = %d, want %d", dimension, reuseLookupTestDimension)
	}

	if server.describeCallCount() != 2 {
		t.Fatalf("DescribeCollection calls = %d, want 2", server.describeCallCount())
	}
}

func TestEmptyReuseCandidatesSkipSourceSchema(t *testing.T) {
	service, server := newReuseLookupTestService(t, nil)
	service.cfg.EmbeddingDimension = 0
	server.describeResponse = func(
		*milvuspb.DescribeCollectionRequest,
	) (*milvuspb.DescribeCollectionResponse, error) {
		return nil, status.Error(codes.Internal, "unexpected DescribeCollection")
	}

	err := service.loadReuseVectorCandidates(
		context.Background(),
		"reuse_source",
		reuseVectorCandidateByID{},
		make(map[string]model.ReuseVector),
	)
	if err != nil {
		t.Fatalf("load empty candidates: %v", err)
	}

	if server.describeCallCount() != 0 {
		t.Fatalf("DescribeCollection calls = %d, want 0", server.describeCallCount())
	}
}

func TestReuseMissingSelectedIDHasNoSideEffects(t *testing.T) {
	content := "missing selected ID content"
	row := reuseLookupRow{
		id:             "selected",
		content:        content,
		contentHash:    ptr(contentHash(content)),
		embeddingModel: ptr("current-model"),
	}
	service, server, embedder := newPublicReuseLookupTestService(t, []reuseLookupRow{row})
	server.getResponse = func(outputFields []string, _ []reuseLookupRow) *milvuspb.QueryResults {
		return reuseLookupQueryResults(outputFields, nil)
	}

	reuse, err := service.LoadReuseVectorsForContents(
		context.Background(),
		"reuse_source",
		[]model.StoredChunk{{Content: content}},
	)
	if err == nil || !strings.Contains(err.Error(), `omitted requested ID "selected"`) {
		t.Fatalf("LoadReuseVectorsForContents error = %v, want omitted selected ID", err)
	}

	if reuse != nil {
		t.Fatalf("reuse = %v, want nil on authoritative read error", reuse)
	}

	if embedder.callCount() != 0 {
		t.Fatalf("embedding calls = %d, want 0", embedder.callCount())
	}

	if server.mutationCallCount() != 0 {
		t.Fatalf("Milvus mutation calls = %d, want 0", server.mutationCallCount())
	}
}

func TestReuseScalarCandidateDiscoveryNeverRequestsVectors(t *testing.T) {
	rows := make([]reuseLookupRow, 0, 16384)

	for index := range 16384 {
		rows = append(
			rows,
			reuseLookupRow{
				id:      fmt.Sprintf("legacy-%05d", index),
				content: "duplicate legacy content",
			},
		)
	}

	service, server := newReuseLookupTestService(t, rows)

	_ = loadReuseLookupRows(t, service, []string{"duplicate legacy content"})

	requests, _ := server.snapshot()
	for _, request := range requests {
		if len(request.IDs) == 0 && slices.Contains(request.OutputFields, denseVectorFieldName) {
			t.Fatalf("scalar candidate request selected vector: %+v", request)
		}
	}
}

func TestReuseModernCandidateDiscoverySelectsOneCompatibleID(t *testing.T) {
	for _, testCase := range []struct {
		name           string
		embeddingModel *string
		wantReuse      bool
	}{
		{name: "null", wantReuse: true},
		{name: "empty", embeddingModel: ptr(""), wantReuse: true},
		{name: "equal", embeddingModel: ptr("current-model"), wantReuse: true},
		{name: "unequal", embeddingModel: ptr("different-model"), wantReuse: false},
	} {
		t.Run(
			testCase.name,
			func(t *testing.T) {
				content := "modern " + testCase.name
				service, server := newReuseLookupTestService(
					t,
					[]reuseLookupRow{
						{
							id:             testCase.name,
							content:        content,
							contentHash:    ptr(contentHash(content)),
							embeddingModel: testCase.embeddingModel,
						},
					},
				)

				reuse := loadReuseLookupRows(t, service, []string{content})
				if testCase.wantReuse && len(reuse) != 1 {
					t.Fatalf("reuse vector count = %d, want 1", len(reuse))
				}

				if !testCase.wantReuse && len(reuse) != 0 {
					t.Fatalf("reuse vector count = %d, want 0", len(reuse))
				}

				requests, _ := server.snapshot()
				ids := reuseLookupGetIDs(requests)
				if testCase.wantReuse && !slices.Equal(ids, []string{testCase.name}) {
					t.Fatalf("vector Get ids = %v, want %q", ids, testCase.name)
				}

				if !testCase.wantReuse && len(ids) != 0 {
					t.Fatalf("vector Get ids = %v, want none", ids)
				}
			},
		)
	}
}

func TestReuseLegacyCandidateDiscoveryQueriesOneContentAtATime(t *testing.T) {
	service, server := newReuseLookupTestService(
		t,
		[]reuseLookupRow{
			{id: "legacy-first", content: "legacy first, [second]"},
			{id: "legacy-second", content: "legacy second"},
		},
	)

	reuse := loadReuseLookupRows(t, service, []string{"legacy first, [second]", "legacy second"})
	if len(reuse) != 2 {
		t.Fatalf("reuse vector count = %d, want 2", len(reuse))
	}

	requests, _ := server.snapshot()
	legacyFilters := make([]string, 0)

	for _, request := range requests {
		if strings.Contains(request.Filter, contentHashFieldName+" is null") {
			legacyFilters = append(legacyFilters, request.Filter)
		}
	}

	if len(legacyFilters) != 2 {
		t.Fatalf("legacy candidate queries = %d, want 2", len(legacyFilters))
	}

	for _, filter := range legacyFilters {
		if strings.Count(filter, "\"") != 2 {
			t.Fatalf("legacy candidate filter = %q, want one content", filter)
		}
	}
}

func TestReuseCandidateDiscoveryRejectsKnownUnequalModel(t *testing.T) {
	unequalModel := "different-model"
	service, server := newReuseLookupTestService(
		t,
		[]reuseLookupRow{
			{
				id:             "unequal",
				content:        "known unequal content",
				contentHash:    ptr(contentHash("known unequal content")),
				embeddingModel: &unequalModel,
			},
		},
	)

	reuse := loadReuseLookupRows(t, service, []string{"known unequal content"})

	if len(reuse) != 0 {
		t.Fatalf("reuse vector count = %d, want 0", len(reuse))
	}

	requests, _ := server.snapshot()
	if ids := reuseLookupGetIDs(requests); len(ids) != 0 {
		t.Fatalf("vector Get ids = %v, included known unequal model", ids)
	}
}

func reuseLookupGetIDs(requests []recordedReuseRequest) []string {
	var ids []string

	for _, request := range requests {
		if len(request.IDs) > 0 && slices.Contains(request.OutputFields, denseVectorFieldName) {
			ids = append(ids, request.IDs...)
		}
	}

	return ids
}

func reuseLookupGetIDsFromServer(server *reuseLookupServer) []string {
	requests, _ := server.snapshot()
	return reuseLookupGetIDs(requests)
}

func ptr(value string) *string {
	return &value
}
